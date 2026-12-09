"""Measure and check single-client throughput and independently graded agent quality."""

import argparse
import hashlib
import json
import math
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import performance_lint as gate
from compare_local import server

from evoninfer import config, hardware
from evoninfer.client import Client
from evoninfer.connection import Connection

EVIDENCE = gate.ROOT / "docs/evidence"
CONTROL_MANIFEST_SHA256 = (
    "e153cae196024f66ce0581de35fbc32bcf445a68633280f6021fb9521006e22b"
)
RECURRENT_GROUPS = {
    "regression": (27131, 84137),
    "confirmation": (39017, 67283),
}


def recurrent_seeds():
    """List all registered single-client seeds in measurement order."""
    return tuple(seed for seeds in RECURRENT_GROUPS.values() for seed in seeds)


def evaluator_digest():
    """Bind independently graded workloads to their drivers and runbook."""
    digest = hashlib.sha256()
    for name in (
        "workload_lint.py",
        "bfcl_holdout.py",
        "evaluate_release.py",
        "recurrent_agent.py",
        "fixtures/recurrent-runbook.txt",
    ):
        digest.update(
            name.encode() + b"\0" + (gate.ROOT / "scripts" / name).read_bytes()
        )
    return digest.hexdigest()


def indexed(rows):
    """Reject missing grades and duplicated case identifiers."""
    result = {row["id"]: row for row in rows}
    if len(result) != len(rows) or any(
        type(row["passed"]) is not bool for row in rows
    ):
        raise ValueError("Missing or duplicate quality grade")
    return result


def inspect_workloads(report, timing):
    """Check full cases, constituent code-test counts and total wall-clock rate."""
    if (
        report["source_sha256"] != gate.source_digest()
        or report["evaluator_sha256"] != evaluator_digest()
        or any(
            report[key] != timing[key]
            for key in (
                "source_sha256",
                "native_sha256",
                "fusion_sha256",
                "profile",
                "bundle_files",
                "hardware",
            )
        )
    ):
        raise ValueError(
            "The quality evidence differs from the measured engine or evaluator"
        )
    reference = json.loads((EVIDENCE / "shipped-quality.json").read_text())
    observed = report["suites"]
    if (
        observed["reasoning"] != reference["reasoning"]
        or observed["local_reference_sha256"] != timing["native_sha256"]
    ):
        raise ValueError(
            "Different generation settings or worker in quality evidence"
        )
    suites = {s["dataset"]: s for s in observed["suites"]}
    if len(suites) != len(observed["suites"]) or suites.keys() != {
        s["dataset"] for s in reference["suites"]
    }:
        raise ValueError("Expected all four bundled quality suites")
    failures = []
    for original in reference["suites"]:
        name = original["dataset"]
        current = suites[name]
        prior, actual = indexed(original["cases"]), indexed(current["cases"])
        if (
            current["fixture_sha256"] != original["fixture_sha256"]
            or prior.keys() != actual.keys()
            or current["status"] != "complete"
            or current["total"] != len(actual)
            or current["passed"] != sum(c["passed"] for c in actual.values())
        ):
            raise ValueError("Incomplete or altered fixture: " + name)
        for ident, old in prior.items():
            new = actual[ident]
            if old["passed"] and not new["passed"]:
                failures.append(f"{name}/{ident} lost a passing case")
            if name == "aider-python":
                for row in (new, old):
                    if row["passed"]:
                        continue
                    if not str(row.get("detail", "")).endswith(" tests"):
                        failures.append(
                            f"{name}/{ident} missing unit-test result"
                        )
                        break
                else:
                    if not old["passed"] and not new["passed"]:
                        a, maximum = map(
                            int, old["detail"].split()[0].split("/")
                        )
                        b, total = map(int, new["detail"].split()[0].split("/"))
                        if maximum != total or not 0 <= a <= b <= total:
                            failures.append(
                                f"{name}/{ident} {b}/{total}, floor {a}/{maximum}"
                            )
    current = report["bfcl"]
    actual = indexed(current["cases"])
    for filename in ("bfcl-stock.json", "bfcl-packaged.json"):
        prior = json.loads((EVIDENCE / filename).read_text())
        expected = indexed(prior["cases"])
        if (
            actual.keys() != expected.keys()
            or any(
                current[k] != prior[k]
                for k in ("upstream", "category", "reasoning", "expected_cases")
            )
            or current["passed"] != sum(c["passed"] for c in actual.values())
            or any(
                actual[i]["input_sha256"] != c["input_sha256"]
                for i, c in expected.items()
            )
        ):
            raise ValueError("BFCL protocol or input fingerprints changed")
        failures.extend(
            f"BFCL/{i} lost a passing case"
            for i, c in expected.items()
            if c["passed"] and not actual[i]["passed"]
        )
    trials = report["recurrent"]["trials"]
    rate, errors = check_recurrent(trials)
    failures.extend(errors)
    control = report["recurrent_control"]
    stock_hash = json.loads(gate.PEERS.read_text())["arms"]["evon"][
        "native_sha256"
    ]
    if (control["manifest_sha256"], control["native_sha256"]) != (
        CONTROL_MANIFEST_SHA256,
        stock_hash,
    ):
        raise ValueError(
            "Single-client control differs from the pinned installed release"
        )
    baseline = control["trials"]
    _, control_errors = check_recurrent(baseline)
    if control_errors:
        failures.extend(
            "Installed control: " + reason for reason in control_errors
        )
    older = json.loads(
        (EVIDENCE / "recurrent-profile-investigation.json").read_text()
    )["profiles"]["installed-control"]["trials"]
    for group, seeds in RECURRENT_GROUPS.items():
        rows = [t for t in trials if t["seed"] in seeds]
        cohort_rate, jobs = recurrent_rates(rows)
        _, floor = recurrent_rates([t for t in baseline if t["seed"] in seeds])
        known = [t for t in older if t["seed"] in seeds]
        if {t["seed"] for t in known} == set(seeds):
            floor = max(floor, recurrent_rates(known)[1])
        if cohort_rate < 100:
            failures.append(
                f"Single-client {group} end-to-end {cohort_rate:.2f} tok/s, required 100"
            )
        if jobs < floor:
            failures.append(
                f"Single-client {group} {jobs:.2f} correct jobs/min, installed floor {floor:.2f}"
            )
    return rate, list(dict.fromkeys(failures))


def recurrent_rates(rows):
    """Pool all generated tokens and correct tickets over the same wall clock."""
    elapsed = sum(t["elapsed_s"] for t in rows)
    return sum(t["output_tokens"] for t in rows) / elapsed, 60 * sum(
        t["passed"] for t in rows
    ) / elapsed


def check_recurrent(trials):
    """Validate every receipt, clock and protocol setting in a recurrent arm."""
    failures = []
    if [t["seed"] for t in trials] != list(recurrent_seeds()):
        raise ValueError("Incomplete single-client holdout")
    tokens = 0
    elapsed = 0
    for t in trials:
        expected_tickets = [f"CI-{t['seed']}-{i:02d}" for i in range(1, 17)]
        cases = t["cases"]
        observed_tickets = [c["ticket"] for c in cases]
        if not cases or observed_tickets != expected_tickets[: len(cases)]:
            raise ValueError(
                "Missing or repeated single-client ticket identity"
            )
        if len(cases) != len(expected_tickets):
            if cases[-1]["passed"] is not False or not cases[-1].get("detail"):
                raise ValueError(
                    "Truncated single-client evidence without a terminal error"
                )
            failures.append(
                f"Single-client {observed_tickets[-1]}: {cases[-1]['detail']}; {len(expected_tickets) - len(cases)} subsequent tickets unattempted"
            )
        if (
            t["concurrency"] != 1
            or t["requested_jobs"] != 16
            or t["reasoning"] != "low"
            or t["response_contract"] != "two-labels"
            or t["user_hint_width"] != 32
            or t["completed_turns_before_hint"] != 1
            or t["first_tool_verify_cap"] != 0
            or t["same_tenant_across_seeds"] is not False
            or t["moe_mode"] is not None
            or t["passed"] != sum(c["passed"] is True for c in cases)
            or t["runbook_sha256"]
            != sha(gate.ROOT / "scripts/fixtures/recurrent-runbook.txt")
            or not math.isfinite(t["elapsed_s"])
            or t["elapsed_s"] <= 0
        ):
            raise ValueError("Single-client cases, settings or clock differ")
        if not all(
            c["passed"] is True
            and all(
                c.get("checks", {}).get(k) is True
                for k in (
                    "tool_and_arguments",
                    "receipt",
                    "status_words",
                    "final_answer",
                )
            )
            for c in t["cases"]
        ):
            failures.append(f"Single-client seed {t['seed']} lost a ticket")
        if any(
            type(c["output_tokens"]) is not int or c["output_tokens"] < 0
            for c in t["cases"]
        ) or t["output_tokens"] != sum(c["output_tokens"] for c in t["cases"]):
            raise ValueError("Invalid single-client token accounting")
        tokens += t["output_tokens"]
        elapsed += t["elapsed_s"]
    return tokens / elapsed, failures


def sha(path):
    """Hash a local worker or compiled Metal resource before measuring."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def measure(args, timing):
    """Run three real evaluators and a matched single-client release control."""
    executable = config.build_dir() / "native/bin/nano"
    bundle = args.bundle.resolve()
    artifacts = {p.name: sha(p) for p in bundle.iterdir() if p.is_file()}
    if (
        timing["profile"] != "m2max-agent"
        or timing["source_sha256"] != gate.source_digest()
        or timing["native_sha256"] != sha(executable)
        or timing["fusion_sha256"] != sha(config.native_library())
        or timing["bundle_files"] != artifacts
        or hardware.identity() != timing["hardware"]
    ):
        raise ValueError(
            "Select the same hardware, worker and M2 Max profile as the timing run"
        )
    meta = {
        k: timing[k]
        for k in (
            "source_sha256",
            "native_sha256",
            "fusion_sha256",
            "profile",
            "bundle_files",
            "hardware",
        )
    }
    control_dir = args.installed_engine.expanduser().resolve().parent
    manifest = control_dir / "SHA256SUMS"
    if sha(manifest) != CONTROL_MANIFEST_SHA256:
        raise ValueError("Supply the pinned installed EvonInfer 0.1.0 engine")
    for line in manifest.read_text().splitlines():
        digest, name = line.split("  ", 1)
        if sha(control_dir / name) != digest:
            raise ValueError("Installed control checksum mismatch for " + name)
    control_native = sha(control_dir / "libexec/native/bin/nano")
    meta["evaluator_sha256"] = evaluator_digest()
    gates = {
        "suites": [
            "evaluate_release.py",
            "--binary",
            str(executable),
            "--allow-code-tests",
        ],
        "recurrent": [
            "recurrent_agent.py",
            "--jobs",
            "16",
            "--effort",
            "low",
            "--compact-report",
            "--user-hint-width",
            "32",
            *[
                arg
                for seed in recurrent_seeds()
                for arg in ("--seed", str(seed))
            ],
        ],
        "bfcl": [
            "bfcl_holdout.py",
            "--checkout",
            str(args.bfcl_checkout.resolve()),
        ],
    }
    gates["recurrent_control"] = gates["recurrent"]
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for key, (script, *options) in gates.items():
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            token = secrets.token_urlsafe(32)
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(
                    ("NANO_", "NANOAGENT_", "NANOATTENTION_", "EVONINFER_")
                )
            }
            env.update(
                EVONINFER_API_KEY=token,
                EVONINFER_HOME=str(directory / key),
                EVONINFER_BUILD=str(config.build_dir()),
                NANO_TARGET_DIR=str(config.model_path("target")),
                NANO_DRAFT_DIR=str(config.model_path("draft")),
            )
            command = [
                sys.executable,
                "-m",
                "evoninfer",
                "serve",
                "--port",
                str(port),
                "--context",
                "16384",
                "--qwen4-m2max-bundle",
                str(bundle),
                "--agent-profile",
                "throughput",
            ]
            if key == "recurrent_control":
                env.pop("EVONINFER_BUILD")
                command = [
                    str(control_dir / "evoninfer"),
                    "serve",
                    "--port",
                    str(port),
                    "--context",
                    "16384",
                ]
            print(f"Measuring {key}", flush=True)
            url = f"http://127.0.0.1:{port}/v1"
            with server(command, env, directory / "service.log") as proc:
                endpoint = Connection(url, token)
                deadline = time.monotonic() + 150
                while True:
                    try:
                        endpoint.request("/v1/models")
                        break
                    except ConnectionError as exc:
                        if (
                            proc.poll() is not None
                            or time.monotonic() > deadline
                        ):
                            raise RuntimeError(
                                "Quality worker startup failed"
                            ) from exc
                        time.sleep(0.35)
                answer = Client(url, token, "warmup").turn(
                    [{"role": "user", "content": "Reply only with 42."}], cap=32
                )
                if answer["content"].strip() != "42":
                    raise ValueError("Quality warmup failed")
                dest = directory / (key + ".json")
                subprocess.run(
                    [
                        sys.executable,
                        str(gate.ROOT / "scripts" / script),
                        "--url",
                        url,
                        *options,
                        "--output",
                        str(dest),
                    ],
                    env=env,
                    check=True,
                )
                meta[key] = json.loads(dest.read_text())
                if key == "recurrent_control":
                    meta[key].update(
                        manifest_sha256=CONTROL_MANIFEST_SHA256,
                        native_sha256=control_native,
                    )
            temp = args.evidence.with_suffix(".partial")
            temp.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
            temp.replace(args.evidence)
    return meta


def main(argv=None):
    """Measure on the reference Mac or check committed evidence on any host."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--evidence", type=Path, default=EVIDENCE / "performance-workloads.json"
    )
    p.add_argument("--timing", type=Path, default=gate.EVIDENCE)
    p.add_argument("--measure", action="store_true")
    p.add_argument("--bundle", type=Path)
    p.add_argument("--bfcl-checkout", type=Path)
    p.add_argument(
        "--installed-engine",
        type=Path,
        default=Path.home()
        / "Library/Application Support/evoninfer/engines/0.1.0/evoninfer",
        help="Path to the pinned EvonInfer 0.1.0 launcher used for the matched single-client control.",
    )
    args = p.parse_args(argv)
    if args.measure and not (args.bundle and args.bfcl_checkout):
        p.error("Set --bundle and --bfcl-checkout to measure")
    try:
        timing = json.loads(args.timing.read_text())
        report = (
            measure(args, timing)
            if args.measure
            else json.loads(args.evidence.read_text())
        )
        rate, failures = inspect_workloads(report, timing)
    except (
        KeyError,
        TypeError,
        ValueError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(
            f"Workload lint: invalid or missing evidence: {exc}",
            file=sys.stderr,
        )
        return 2
    print(f"Single-client observed end-to-end rate: {rate:.2f} tok/s")
    for message in failures:
        print(message)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
