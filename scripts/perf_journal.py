"""Run a declared benchmark and verify the engineering record behind a public result."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from string import Template
from uuid import uuid4

from public_diagnostics import private_material, public_native_diagnostic

ROOT = Path(__file__).resolve().parents[1]
STUDIES = Path("docs/performance/experiments")
FIELDS = (
    "workload",
    "baseline",
    "change",
    "hypothesis",
    "metric",
    "controls",
    "decision_rule",
)
# These published measurements predate the journal. Keep their original limitations explicit.
HISTORICAL = {
    (
        "recurrent-single-v1",
        "default",
        "docs/evidence/qwen4-m2max.json",
    ): "505f69e219a01fd86125cc860d206cd5a91c73c09758dbf95818130f92431f52",
    (
        "ci-four-v1",
        "m2max-agent",
        "docs/evidence/m2max-candidate-96-timing.json",
    ): "4c58171afd068a3b59f650522b1d29778267270b5acde4982682a60b74d5e344",
}


def sha(path):
    """Stream a file into a SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    """Read one JSON measurement or review."""
    return json.loads(path.read_text())


def json_bytes(value):
    """Encode receipts and case ledgers in their recorded byte format."""
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def save(path, value):
    """Replace one self-contained receipt atomically."""
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(json_bytes(value))
    tmp.replace(path)


def utc():
    """Timestamp a benchmark event in UTC."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def require_text(record, fields):
    """Require an explicit description for each decision field."""
    for key in fields:
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"Describe {key} in the experiment record")


def read_plan(study):
    """Validate the study before allocating a benchmark attempt."""
    plan = load(study / "plan.json")
    require_text(plan, FIELDS)
    if plan["origin"] == "reconstructed":
        require_text(plan, ("missing_at_measurement",))
    elif plan["origin"] == "prospective":
        command = plan.get("command")
        if (
            not isinstance(command, list)
            or not all(isinstance(x, str) and x for x in command)
            or command.count("{output}") != 1
        ):
            raise ValueError(
                "Declare the benchmark command with one {output} argument"
            )
        if not isinstance(plan.get("inputs"), dict) or not plan["inputs"]:
            raise ValueError(
                "Declare the files that identify the measured implementation"
            )
        retain = plan.get("retain_inputs", [])
        if not isinstance(retain, list) or not all(
            isinstance(name, str) and name in plan["inputs"] for name in retain
        ):
            raise ValueError("Name declared files in retain_inputs")
    else:
        raise ValueError("Choose prospective or reconstructed provenance")
    return plan


def evidence_path(root, name):
    """Resolve an evidence reference inside the repository."""
    path = (root / name).resolve()
    if not any(
        path.is_relative_to(root / base)
        for base in ("docs/evidence", str(STUDIES), "website/public/benchmarks")
    ):
        raise ValueError(
            f"Evidence must be inside a benchmark directory: {name}"
        )
    return path


def read_receipt(attempt, plan, plan_sha):
    """Check attempt integrity and return the status and eligible case digest."""
    record = load(attempt / "receipt.json")
    if (
        record["plan_sha256"] != plan_sha
        or record["command"] != plan["command"]
    ):
        raise ValueError(
            f"The declared experiment plan changed after {attempt.name} started"
        )
    if record["status"] not in {"running", "failed", "complete"}:
        raise ValueError("Unknown benchmark attempt status")
    raw = attempt / "cases.json"
    if record["status"] == "running":
        return "running", None
    start, end = [
        datetime.fromisoformat(record[key])
        for key in ("started_at", "ended_at")
    ]
    if start.tzinfo is None or end.tzinfo is None or end < start:
        raise ValueError("Invalid experiment attempt timestamps")
    if record["case_sha256"] != (sha(raw) if raw.exists() else None):
        raise ValueError(
            "The attempt's case file no longer matches its receipt"
        )
    if raw.is_file() and private_material(raw.read_text()):
        raise ValueError(f"Private material in public case ledger: {raw.name}")
    patch = attempt / "source.patch"
    if record.get("patch_sha256") != (sha(patch) if patch.exists() else None):
        raise ValueError(
            "The measured source patch no longer matches its receipt"
        )
    if record["status"] == "complete":
        inputs = record["inputs_sha256"]
        if (
            not raw.is_file()
            or record["exit_code"] != 0
            or inputs.keys() != plan["inputs"].keys()
            or not all(
                re.fullmatch(r"[0-9a-f]{64}", value)
                for value in inputs.values()
            )
            or not re.fullmatch(r"[0-9a-f]{40}", record["commit"])
        ):
            raise ValueError(
                "Missing successful command, source or measured inputs"
            )
        if record.get("retained_inputs", {}) != {
            name: inputs[name] for name in plan.get("retain_inputs", [])
        }:
            raise ValueError(
                "The retained binary digests differ from the measured inputs"
            )
        hw = record["hardware"]
        needs_reference = plan["workload"] in {
            "ci-four-v1",
            "recurrent-single-v1",
        }
        reference = (hw["chip"], hw["gpu_cores"], hw["ram_bytes"]) == (
            "Apple M2 Max",
            38,
            96 << 30,
        )
        if (
            not record["untracked_source_sha256"]
            and "original_case_sha256" not in record
            and (not needs_reference or reference)
        ):
            return "complete", record["case_sha256"]
    return record["status"], None


def check(root, required=()):
    """Match each public claim to an exact profile, workload and reviewed evidence file."""
    claims = set()
    for directory in sorted((root / STUDIES).glob("*/")):
        if not directory.is_dir():
            continue
        study = directory / "plan.json"
        if not study.is_file():
            raise ValueError(f"Missing experiment plan in {directory.name}")
        plan = read_plan(directory)
        completed = set()
        finished = {}
        for attempt in sorted((directory / "attempts").glob("*")):
            if attempt.is_dir():
                status, case_digest = read_receipt(attempt, plan, sha(study))
                if status != "running":
                    finished[attempt.name] = sha(attempt / "receipt.json")
                if case_digest:
                    completed.add(case_digest)
        review_path = directory / "review.json"
        if not review_path.exists():
            if finished:
                raise ValueError(
                    f"Review the finished attempts in {directory.name}"
                )
            continue
        review = load(review_path)
        if finished != review.get("attempts", {}):
            raise ValueError(
                f"Include every finished attempt and its receipt in {directory.name}"
            )
        require_text(review, ("observation", "limits", "lesson", "next"))
        if review["decision"] not in {
            "retain-observation",
            "reject",
            "iterate",
            "submit-for-qualification",
        }:
            raise ValueError("Record an explicit engineering decision")
        evidence = review["evidence"]
        if not isinstance(evidence, dict) or not evidence:
            raise ValueError("Link measured evidence in the experiment review")
        for name, digest in evidence.items():
            if sha(evidence_path(root, name)) != digest:
                raise ValueError(f"Reviewed evidence changed: {name}")
        for claim in review["claims"]:
            name = claim["file"]
            key = (plan["workload"], claim["profile"], name)
            if name not in evidence or key in claims:
                raise ValueError(
                    "Duplicate claim or unreviewed primary evidence"
                )
            if plan["origin"] == "reconstructed":
                if HISTORICAL.get(key) != evidence[name]:
                    raise ValueError(
                        "New public records require a contemporaneous experiment"
                    )
            elif evidence[name] not in completed:
                raise ValueError(
                    "The public result needs a successful attempt with recoverable sources and the same case file"
                )
            claims.add(key)
    missing = set(required) - claims
    if missing:
        raise ValueError(
            f"Missing reviewed performance experiment for {sorted(missing)}"
        )
    return claims


def public_preset_copy(root, git, base, receipt, old_record):
    """Prove that only private startup paths changed since the measured receipt."""
    raw = receipt.with_name("cases.json")
    if not (root / raw).is_file() or not (root / receipt).is_file():
        return False
    previous = subprocess.run(
        [*git, "show", f"{base}:{raw.as_posix()}"], capture_output=True
    )
    measured = old_record["case_sha256"]
    if (
        previous.returncode
        or hashlib.sha256(previous.stdout).hexdigest() != measured
    ):
        return False
    data = json.loads(previous.stdout)
    if not isinstance(data, dict) or not isinstance(data.get("arms"), list):
        return False
    changed = False
    for arm in data["arms"]:
        if not isinstance(arm, dict) or not isinstance(
            arm.get("diagnostics"), list
        ):
            continue
        for i, line in enumerate(arm["diagnostics"]):
            if isinstance(line, str) and private_material(line):
                public = public_native_diagnostic(line)
                if public != line:
                    arm["diagnostics"][i] = public
                    changed = True
    public_sha = hashlib.sha256(json_bytes(data)).hexdigest()
    expected_receipt = {
        **old_record,
        "original_case_sha256": measured,
        "case_sha256": public_sha,
    }
    return (
        changed
        and sha(root / raw) == public_sha
        and (root / receipt).read_bytes() == json_bytes(expected_receipt)
    )


def check_history(root, base):
    """Prevent a later patch from replacing or removing a finished attempt."""
    if not re.fullmatch("[0-9a-f]{40}", base):
        raise ValueError("Compare the journal against a full Git commit")
    git = ["git", "-C", str(root)]
    changed = subprocess.check_output(
        [
            *git,
            "diff",
            "--no-renames",
            "--diff-filter=MDT",
            "--name-only",
            "-z",
            base,
            "--",
            str(STUDIES),
        ]
    )
    for raw in changed.split(b"\0"):
        if not raw:
            continue
        path = Path(os.fsdecode(raw))
        parts = path.relative_to(STUDIES).parts
        if len(parts) < 4 or parts[1] != "attempts":
            continue
        receipt = STUDIES.joinpath(*parts[:3], "receipt.json")
        old = subprocess.run(
            [*git, "show", f"{base}:{receipt.as_posix()}"], capture_output=True
        )
        if old.returncode == 0 and (record := json.loads(old.stdout))[
            "status"
        ] in {"complete", "failed"}:
            if path.name in {
                "cases.json",
                "receipt.json",
            } and public_preset_copy(root, git, base, receipt, record):
                continue
            raise ValueError(
                f"Preserve the finished attempt at {receipt.parent}. Add a new attempt or update its review."
            )


def snapshot(root, plan):
    """Fingerprint the declared executable, configuration and grading inputs."""
    return {
        name: sha(root / Template(value).substitute(os.environ))
        for name, value in plan["inputs"].items()
    }


def retain_inputs(root, plan, names, store):
    """Keep verified external build artifacts across worktree and cache cleanup."""
    kept = {}
    for name in names:
        if name not in plan.get("inputs", {}):
            raise ValueError(f"Unknown experiment input {name}")
        source = root / Template(plan["inputs"][name]).substitute(os.environ)
        digest = sha(source)
        obj = store / digest
        obj.parent.mkdir(parents=True, exist_ok=True)
        if obj.exists():
            if sha(obj) != digest:
                raise ValueError(f"Retained artifact is corrupt at {obj}")
        else:
            with tempfile.NamedTemporaryFile(dir=store, delete=False) as stream:
                temporary = Path(stream.name)
            try:
                shutil.copyfile(source, temporary)
                if sha(temporary) != digest:
                    raise ValueError(f"Input changed while preserving {name}")
                temporary.chmod(0o500 if os.access(source, os.X_OK) else 0o400)
                temporary.replace(obj)
            finally:
                temporary.unlink(missing_ok=True)
        kept[name] = digest
    return kept


def default_store():
    """Choose a durable per-user artifact directory outside build caches."""
    return Path(
        os.environ.get(
            "EVON_PERF_ARTIFACTS",
            Path.home()
            / "Library/Application Support/EvonWork/Performance/objects",
        )
    ).expanduser()


def run(root, study):
    """Create a fresh receipt before starting a process. Keep partial files on failure."""
    from evoninfer import hardware

    plan = read_plan(study)
    if plan["origin"] != "prospective":
        raise ValueError(
            "Start a new prospective study to repeat a reconstructed result"
        )
    attempt = (
        study
        / "attempts"
        / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
            + uuid4().hex[:8]
        )
    )
    report = attempt / "cases.json"
    receipt = attempt / "receipt.json"

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(root), *args], text=True
        ).strip()

    def conditions():
        sample = hardware.sample()
        state = {
            k: sample[k]
            for k in (
                "sampled_at",
                "pressure",
                "gpu_system_in_use_bytes",
                "swap_used_bytes",
            )
            if k in sample
        }
        if sys.platform == "darwin":
            for key, flag in (("power_source", "batt"), ("thermal", "therm")):
                try:
                    result = subprocess.run(
                        ["/usr/bin/pmset", "-g", flag],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                except (OSError, subprocess.TimeoutExpired):
                    continue
                state[key] = (
                    result.stdout.strip().splitlines()[0:1]
                    if key == "power_source"
                    else result.stdout.strip().splitlines()
                )
        return state

    record = dict(
        status="running",
        started_at=utc(),
        plan_sha256=sha(study / "plan.json"),
        commit=git("rev-parse", "HEAD"),
        hardware=hardware.identity(),
        os_build=hardware.os_build(),
        command=plan["command"],
        inputs_sha256={},
    )
    # Concurrent release checks must see either no attempt or a complete first receipt.
    attempt.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=study, prefix=".starting-") as staging:
        prepared = Path(staging) / "attempt"
        prepared.mkdir()
        save(prepared / "receipt.json", record)
        prepared.rename(attempt)
    print(f"Recording {attempt.relative_to(root)}", flush=True)
    code = 1
    try:
        record["inputs_sha256"] = snapshot(root, plan)
        record["retained_inputs"] = retain_inputs(
            root, plan, plan.get("retain_inputs", []), default_store()
        )
        record["conditions_before"] = conditions()
        # Keep the measured source patch when prototyping on top of a commit.
        paths = [
            "src/evoninfer",
            "native",
            "scripts",
            "uv.lock",
            "pyproject.toml",
        ]
        patch = subprocess.check_output(
            ["git", "-C", str(root), "diff", "--binary", "HEAD", "--", *paths]
        )
        untracked = git(
            "ls-files", "--others", "--exclude-standard", "--", *paths
        ).splitlines()
        record["untracked_source_sha256"] = {
            name: sha(root / name) for name in untracked
        }
        if patch:
            path = attempt / "source.patch"
            path.write_bytes(patch)
            record["patch_sha256"] = sha(path)
        save(receipt, record)
        command = [
            str(report)
            if arg == "{output}"
            else Template(arg).substitute(os.environ)
            for arg in plan["command"]
        ]
        code = subprocess.run(command, cwd=root, check=False).returncode
        if code == 0:
            load(report)
            if (
                record["inputs_sha256"] != snapshot(root, plan)
                or sha(study / "plan.json") != record["plan_sha256"]
            ):
                raise ValueError(
                    "Measured inputs or plan changed during the benchmark"
                )
            record["status"] = "complete"
    except KeyboardInterrupt:
        code = 130
    finally:
        if record["status"] != "complete":
            record["status"] = "failed"
            code = code or 1
        record.update(
            exit_code=code,
            ended_at=utc(),
            case_sha256=sha(report) if report.is_file() else None,
        )
        try:
            record["conditions_after"] = conditions()
        finally:
            save(receipt, record)
    return code


def main():
    """Run a registered experiment or verify reviewed case records."""
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("check").add_argument(
        "--base", help="Compare completed attempts against this Git commit"
    )
    subs.add_parser("run").add_argument(
        "study", help="Study directory name under docs/performance/experiments"
    )
    pin = subs.add_parser(
        "pin",
        help="Preserve declared binary inputs on this Mac without starting a benchmark",
    )
    pin.add_argument("study")
    pin.add_argument("names", nargs="+")
    args = parser.parse_args()
    if args.action == "check":
        if args.base:
            check_history(ROOT, args.base)
        print(
            f"Verified experiment journal with {len(check(ROOT, HISTORICAL))} reviewed public claims."
        )
        return 0
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.study):
        raise ValueError("Invalid study directory name")
    if args.action == "pin":
        store = default_store()
        kept = retain_inputs(
            ROOT, read_plan(ROOT / STUDIES / args.study), args.names, store
        )
        for name, digest in kept.items():
            print(f"{name}  {store / digest}")
        return 0
    return run(ROOT, ROOT / STUDIES / args.study)


if __name__ == "__main__":
    sys.exit(main())
