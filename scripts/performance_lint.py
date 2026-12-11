"""Check matched real-Mac evidence and return a failing status for a regression."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from score_agent_trials import pool_trials

from evoninfer import config
from evoninfer.benchmark import ticket_case

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "docs/evidence/performance-gate.json"
PEERS = ROOT / "docs/evidence/macos-agent-peers.json"
STOCK = "6e5db4a76c35a301936b9e19d94f6aa572b13eef"
GROUPS = {
    "development": (1208, 1209, 1217, 1301),
    "holdout": (91219, 81373, 40729, 28301),
}
SEEDS = tuple(seed for group in GROUPS.values() for seed in group)
GAIN = 1.40
PROTOCOL = {
    "version": 2,
    "jobs": 8,
    "clients": 4,
    "reference_lines": 160,
    "context": 16384,
    "output_cap": 256,
    "temperature": 0,
    "reasoning": "off",
    "stock": STOCK,
    "stock_cache": "fresh cartridges, 12 GiB, 256-token minimum",
    "warmup": "one untimed generation of 42 per fresh server",
    "target": config.MODEL_FILES["target"][1],
    "draft": config.MODEL_FILES["draft"][1],
}


def source_digest(root=ROOT):
    """Bind evidence to serving, grading and compiled inputs across platforms."""
    paths = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            "src/evoninfer",
            "native",
            "uv.lock",
            "pyproject.toml",
            "scripts/build_native.py",
            "scripts/compare_local.py",
            "scripts/score_agent_trials.py",
            "scripts/performance_lint.py",
        ]
    ).split(b"\0")
    digest = hashlib.sha256()
    for raw in sorted(set(paths) - {b""}):
        path = root / raw.decode()
        if not path.is_file():
            continue
        if raw.startswith(b"src/evoninfer/") and not (
            path.suffix == ".py" or raw.startswith(b"src/evoninfer/data/")
        ):
            continue
        digest.update(raw + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def evaluate(report, peers, current):
    """Recompute every grade total, paired loss, pooled rate and nearest-rank P95."""
    if report["protocol"] != PROTOCOL:
        raise ValueError(
            "Protocol differs from the pinned cache-enabled control"
        )
    if report["source_sha256"] != current:
        raise ValueError(
            "The measured serving or grading sources changed. Remeasure on the reference Mac"
        )
    host = report["hardware"]
    if (host["chip"], host["gpu_cores"], host["ram_bytes"], host["arch"]) != (
        "Apple M2 Max",
        38,
        96 << 30,
        "arm64",
    ):
        raise ValueError("Expected the reference 38-core M2 Max with 96 GiB")
    if report["stock_sha256"] != peers["arms"]["nano77cache"]["native_sha256"]:
        raise ValueError("Incorrect upstream executable")
    if report["profile"] not in ("default", "m2max-agent"):
        raise ValueError("Unknown measured profile")
    if (
        report["profile"] == "m2max-agent"
        and not {
            "manifest.json",
            "pipelines.metallib",
            "kernels.txt",
            "coefficients.metal",
        }
        <= report.get("bundle_files", {}).keys()
    ):
        raise ValueError("Missing a compiled specialization artifact")
    for key in ("native_sha256", "fusion_sha256", "weights_sha256"):
        if (
            not isinstance(report[key], str)
            or len(bytes.fromhex(report[key])) != 32
        ):
            raise ValueError("Missing build or model digest: " + key)
    if report["weights_sha256"] != locked_weight_digest():
        raise ValueError("Measured weights differ from the release file lock")
    trials = report["trials"]
    if [t["seed"] for t in trials] != list(SEEDS):
        raise ValueError("Every preregistered seed is required once, in order")
    planned_warmups = [(t["seed"], arm) for t in trials for arm in t["order"]]
    warmups = report["warmups"]
    if (
        not isinstance(warmups, list)
        or [(w["seed"], w["arm"]) for w in warmups] != planned_warmups
        or any(type(w["passed"]) is not bool for w in warmups)
    ):
        raise ValueError(
            "Require one recorded warmup outcome per fresh arm in order"
        )
    checks = []
    for name, seeds in GROUPS.items():
        rows = [t for t in trials if t["seed"] in seeds]
        expected = {"trials": []}
        for t in rows:
            seed = t["seed"]
            order = (
                ["stock", "fused"]
                if SEEDS.index(seed) % 2 == 0
                else ["fused", "stock"]
            )
            if t["order"] != order or t.get("stock_reused") is not False:
                raise ValueError(
                    "Missing fresh paired controls or incorrect run order"
                )
            expected["trials"].append(
                {
                    "seed": seed,
                    "stock": {
                        "jobs": 8,
                        "clients": 4,
                        "reference_lines": 160,
                        "cases": [
                            {
                                "index": i,
                                "input_sha256": ticket_case(seed, i, 160)[-1],
                            }
                            for i in range(8)
                        ],
                    },
                }
            )
            for arm in order:
                if t[arm]["seed"] != seed:
                    raise ValueError("Arm seed differs from the pair")
        base, new = [
            pool_trials([t[a] for t in rows], expected)
            for a in ("stock", "fused")
        ]
        if not base["passed"]:
            raise ValueError(
                "No correct control jobs, so the gain is undefined"
            )
        # Also retain the fastest published result on precisely the same tasks.
        best = base["correct_per_minute"]
        if name == "development":
            controls = ("evon", "omlx", "nano75", "nano77", "nano77cache")
            best = max(
                best,
                *(peers["arms"][k]["correct_per_minute"] for k in controls),
            )
        required = GAIN * best
        lost = [
            f"{s['seed']}/{a['index']}"
            for s, n in zip(base["seeds"], new["seeds"], strict=True)
            for a, b in zip(s["cases"], n["cases"], strict=True)
            if a["passed"] and not b["passed"]
        ]
        failures = []
        if any(not w["passed"] for w in warmups if w["seed"] in seeds):
            failures.append("warmup")
        if lost or new["passed"] != new["requested"]:
            failures.append("correctness")
        if new["correct_per_minute"] < required:
            failures.append("throughput")
        if new["p95_job_s"] > base["p95_job_s"]:
            failures.append("p95")
        checks.append(
            dict(
                group=name,
                passed=new["passed"],
                requested=new["requested"],
                lost=lost,
                stock_correct_min=base["correct_per_minute"],
                candidate_correct_min=new["correct_per_minute"],
                required_correct_min=required,
                stock_p95_s=base["p95_job_s"],
                candidate_p95_s=new["p95_job_s"],
                failures=failures,
            )
        )
    return checks


def locked_weight_digest():
    """Identify the full target and draft file locks, including the tokenizer."""
    lock = json.loads((config.DATA / "setup-files.json").read_text())
    specs = [lock[k] for k in ("MLX Q4", "DFlash2")]
    return hashlib.sha256(
        json.dumps(specs, sort_keys=True).encode()
    ).hexdigest()


def main(argv=None):
    """Return zero only when both measured suites satisfy every release limit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    args = parser.parse_args(argv)
    try:
        report = json.loads(args.evidence.read_text())
        checks = evaluate(
            report, json.loads(PEERS.read_text()), source_digest()
        )
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        OverflowError,
        subprocess.CalledProcessError,
    ) as exc:
        print(
            f"Performance lint: invalid or missing evidence: {exc}",
            file=sys.stderr,
        )
        return 2
    for row in checks:
        print(
            f"{row['group']}: {row['passed']}/{row['requested']} correct, "
            f"{row['candidate_correct_min']:.2f} correct/min (required {row['required_correct_min']:.2f}), "
            f"P95 {row['candidate_p95_s']:.2f}s (limit {row['stock_p95_s']:.2f}s), "
            f"lost control passes {row['lost']}, "
            f"{', '.join(row['failures']) or 'PASS'}"
        )
    return int(any(row["failures"] for row in checks))


if __name__ == "__main__":
    sys.exit(main())
