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


def read_plan(study, *, execution=False):
    """Validate a plan. Historical replay may use a byte-identical source archive."""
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
    if study.parent.resolve() == (ROOT / STUDIES).resolve() and (
        "src/evoninfer/cli.py" in plan.get("inputs", {}).values()
    ):
        archive = ROOT / "docs/performance/archives/cli-070"
        manifest = load(archive / "plans.json")
        if study.name in manifest["plans"]:
            source = archive / "cli.py.txt"
            if (
                sha(study / "plan.json") != manifest["plans"][study.name]
                or sha(source) != manifest["sha256"]
            ):
                raise ValueError("Historical CLI source or plan changed")
            for key, name in plan["inputs"].items():
                if name != "src/evoninfer/cli.py":
                    continue
                if execution:
                    if sha(ROOT / name) != manifest["sha256"]:
                        raise ValueError(
                            "Register a new plan for the changed CLI"
                        )
                else:
                    plan["inputs"][key] = source.relative_to(ROOT).as_posix()
    # A replay must verify the API that actually ran, even after a release
    # changes the admission path. Never fingerprint archived bytes for a
    # process that will import the live implementation.
    if study.parent.resolve() == (
        ROOT / STUDIES
    ).resolve() and study.name.startswith("mac16-"):
        for owner in ("mac16-guarded-cancel", "mac16-guarded-active"):
            archive = ROOT / STUDIES / owner / "sources"
            manifest = load(archive / "plans.json")
            if study.name not in manifest["plans"]:
                continue
            source = archive / "api.py.txt"
            if (
                sha(study / "plan.json") != manifest["plans"][study.name]
                or plan["inputs"]["api.py"] != "src/evoninfer/api.py"
                or sha(source) != manifest["sha256"]
            ):
                raise ValueError("Historical API source or plan changed")
            if execution:
                if sha(ROOT / plan["inputs"]["api.py"]) != manifest["sha256"]:
                    raise ValueError("Register a new plan for the changed API")
            else:
                plan["inputs"]["api.py"] = source.relative_to(ROOT).as_posix()
    if (
        study.parent.resolve() == (ROOT / STUDIES).resolve()
        and "-adaptive-" in study.name
    ):
        archive = ROOT / "docs/performance/archives/adaptive-v1"
        manifest = load(archive / "manifest.json")
        if study.name in manifest["plans"]:
            if sha(study / "plan.json") != manifest["plans"][study.name]:
                raise ValueError("Historical Metal plan changed")
            for key, name in plan["inputs"].items():
                digest = manifest["files"].get(name)
                if digest is None:
                    continue
                source = archive / (Path(name).name + ".txt")
                if sha(source) != digest:
                    raise ValueError("Historical Metal source changed")
                if execution:
                    if sha(ROOT / name) != digest:
                        raise ValueError(
                            "Register a new plan for the changed Metal reader"
                        )
                else:
                    plan["inputs"][key] = source.relative_to(ROOT).as_posix()
    # Release 0.9 changes how signed weights reach the reader. Only the
    # enumerated pre-upgrade receipts can use the archived 0.8 service.
    if study.parent.resolve() == (
        ROOT / STUDIES
    ).resolve() and study.name.startswith("mac16-"):
        archive = ROOT / "docs/performance/archives/weights-080"
        manifest = load(archive / "manifest.json")
        if study.name in manifest["plans"]:
            if sha(study / "plan.json") != manifest["plans"][study.name]:
                raise ValueError("Historical IQ1 plan changed")
            for key, name in plan["inputs"].items():
                digest = manifest["files"].get(name)
                if digest is None:
                    continue
                source = archive / (Path(name).name + ".txt")
                if sha(source) != digest:
                    raise ValueError("Historical IQ1 service source changed")
                if execution:
                    if sha(ROOT / name) != digest:
                        raise ValueError(
                            "Register a new plan for the changed IQ1 service"
                        )
                else:
                    plan["inputs"][key] = source.relative_to(ROOT).as_posix()
    return plan


def audited_source(plan, key, live):
    """Require the named driver or its exact pre-transition source snapshot."""
    expected = Path(live).resolve()
    recorded = ROOT / plan["inputs"][key]
    archive = ROOT / "docs/performance/archives/adaptive-v1"
    if recorded != expected and recorded != archive / (expected.name + ".txt"):
        raise ValueError("Unexpected Metal audit source")
    return sha(recorded)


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
        if not record["untracked_source_sha256"] and (
            not needs_reference or reference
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
        if old.returncode == 0 and json.loads(old.stdout)["status"] in {
            "complete",
            "failed",
        }:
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
    import perf_host

    from evoninfer import hardware

    plan = read_plan(study, execution=True)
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
        # Exclude the journal's input hashing from command-level contention data.
        before = perf_host.sample()
        try:
            code = subprocess.run(command, cwd=root, check=False).returncode
        finally:
            usage = perf_host.interval(before, perf_host.sample())
            if usage is not None:
                record["command_cpu"] = usage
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
