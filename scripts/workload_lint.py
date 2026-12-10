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
RECURRENT_SEEDS = (27131, 84137)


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
    if timing["protocol"]["version"] >= 2:
        warmups = report.get("warmups")
        if (
            not isinstance(warmups, dict)
            or warmups.keys()
            != {
                "suites",
                "recurrent",
                "bfcl",
            }
            or any(type(passed) is not bool for passed in warmups.values())
        ):
            raise ValueError("Missing or invalid per-worker quality warmup")
        failures.extend(
            f"{key} warmup failed"
            for key, passed in warmups.items()
            if not passed
        )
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
    if [t["seed"] for t in trials] != list(RECURRENT_SEEDS):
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
    rate = tokens / elapsed
    if rate < 100:
        failures.append(
            f"Single-client end-to-end {rate:.2f} tok/s, required 100"
        )
    return rate, list(dict.fromkeys(failures))


def sha(path):
    """Hash a local worker or compiled Metal resource before measuring."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def checkpoint(path, report):
    """Keep the last complete grade or warmup even if a later worker fails."""
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def measure(args, timing):
    """Run three real evaluators through the selected local serving profile."""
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
    meta["evaluator_sha256"] = evaluator_digest()
    meta["warmups"] = {}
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
            *[arg for seed in RECURRENT_SEEDS for arg in ("--seed", str(seed))],
        ],
        "bfcl": [
            "bfcl_holdout.py",
            "--checkout",
            str(args.bfcl_checkout.resolve()),
        ],
    }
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
                try:
                    answer = Client(url, token, "warmup").turn(
                        [{"role": "user", "content": "Reply only with 42."}],
                        cap=32,
                    )
                    meta["warmups"][key] = answer["content"].strip() == "42"
                except (OSError, RuntimeError, ValueError, KeyError, TypeError):
                    meta["warmups"][key] = False
                    checkpoint(args.evidence, meta)
                    raise
                checkpoint(args.evidence, meta)
                dest = directory / (key + ".json")
                try:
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
                finally:
                    if dest.is_file():
                        meta[key] = json.loads(dest.read_text())
                        checkpoint(args.evidence, meta)
    return meta


def main(argv=None):
    """Measure on the reference Mac or check committed evidence on any host."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--evidence", type=Path, default=EVIDENCE / "performance-workloads.json"
    )
    p.add_argument("--timing", type=Path, default=gate.EVIDENCE)
    p.add_argument("--measure", action="store_true")
    p.add_argument(
        "--record-study",
        action="store_true",
        help="Record a completed study including failed thresholds.",
    )
    p.add_argument("--bundle", type=Path)
    p.add_argument("--bfcl-checkout", type=Path)
    args = p.parse_args(argv)
    if args.measure and not (args.bundle and args.bfcl_checkout):
        p.error("Set --bundle and --bfcl-checkout to measure")
    if args.record_study and not args.measure:
        p.error("--record-study requires --measure")
    try:
        timing = json.loads(args.timing.read_text())
        report = (
            measure(args, timing)
            if args.measure
            else json.loads(args.evidence.read_text())
        )
        rate, failures = inspect_workloads(report, timing)
        if args.measure:
            report["acceptance"] = dict(
                qualified=not failures,
                tokens_per_second=rate,
                failures=failures,
            )
            checkpoint(args.evidence, report)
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
    return int(bool(failures) and not args.record_study)


if __name__ == "__main__":
    sys.exit(main())
