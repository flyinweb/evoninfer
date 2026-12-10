"""Run a declared benchmark and verify the engineering record behind a public result."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from string import Template
from uuid import uuid4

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


def save(path, value):
    """Replace one self-contained receipt atomically."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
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


def read_receipt(attempt, plan_sha):
    """Check attempt integrity and return a recoverable successful result digest."""
    record = load(attempt / "receipt.json")
    if record["plan_sha256"] != plan_sha:
        raise ValueError(
            f"The declared experiment plan changed after {attempt.name} started"
        )
    if record["status"] not in {"running", "failed", "complete"}:
        raise ValueError("Unknown benchmark attempt status")
    raw = attempt / "cases.json"
    if record["status"] == "running":
        return None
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
    patch = attempt / "source.patch"
    if record.get("patch_sha256") != (sha(patch) if patch.exists() else None):
        raise ValueError(
            "The measured source patch no longer matches its receipt"
        )
    if record["status"] == "complete":
        if (
            not raw.is_file()
            or record["exit_code"] != 0
            or not record["inputs_sha256"]
            or not re.fullmatch(r"[0-9a-f]{40}", record["commit"])
        ):
            raise ValueError(
                "Missing successful command, source or measured inputs"
            )
        if not record["untracked_source_sha256"]:
            return record["case_sha256"]
    return None


def check(root, required=()):
    """Match each public claim to an exact profile, workload and reviewed evidence file."""
    claims = set()
    for study in sorted((root / STUDIES).glob("*/plan.json")):
        directory = study.parent
        plan = read_plan(directory)
        completed = set()
        for attempt in sorted((directory / "attempts").glob("*")):
            if attempt.is_dir():
                completed.add(read_receipt(attempt, sha(study)))
        review_path = directory / "review.json"
        if not review_path.exists():
            continue
        review = load(review_path)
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


def snapshot(root, plan):
    """Fingerprint the declared executable, configuration and grading inputs."""
    return {
        name: sha(root / Template(value).substitute(os.environ))
        for name, value in plan["inputs"].items()
    }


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
    attempt.mkdir(parents=True, exist_ok=False)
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
    save(receipt, record)
    print(f"Recording {attempt.relative_to(root)}", flush=True)
    code = 1
    try:
        record["inputs_sha256"] = snapshot(root, plan)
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
        save(receipt, record)
        record["conditions_after"] = conditions()
        save(receipt, record)
    return code


def main():
    """Run a registered experiment or verify reviewed case records."""
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("check")
    subs.add_parser("run").add_argument(
        "study", help="Study directory name under docs/performance/experiments"
    )
    args = parser.parse_args()
    if args.action == "check":
        print(
            f"Verified experiment journal with {len(check(ROOT))} reviewed public claims."
        )
        return 0
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.study):
        raise ValueError("Invalid study directory name")
    return run(ROOT, ROOT / STUDIES / args.study)


if __name__ == "__main__":
    sys.exit(main())
