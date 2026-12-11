"""Check the additional 40 percent target against the frozen and fresh EvonInfer controls."""

import argparse
import json
import sys
from pathlib import Path

import performance_lint as gate
import workload_lint
from experiments.host_load import contention
from measure_m2_agent import CONTROL, summarize
from perf_journal import sha


def reviewed(path):
    """Require an intact, completed case record with a reviewed journal receipt."""
    path = path.resolve()
    attempt = path.parent
    study = attempt.parent.parent
    if (
        path.name != "cases.json"
        or study.parent != gate.ROOT / "docs/performance/experiments"
    ):
        raise ValueError("Provide a case ledger from a registered experiment")
    receipt = json.loads((attempt / "receipt.json").read_bytes())
    review = json.loads((study / "review.json").read_bytes())
    file_hash = sha(path)
    if (
        receipt["status"] != "complete"
        or receipt["plan_sha256"] != sha(study / "plan.json")
        or receipt["case_sha256"] != file_hash
        or review["attempts"].get(attempt.name) != sha(attempt / "receipt.json")
        or review["evidence"].get(str(path.relative_to(gate.ROOT))) != file_hash
    ):
        raise ValueError(
            "The attempt, evidence or review is incomplete or changed"
        )
    return json.loads(path.read_bytes()), receipt


def evaluate(report, frozen):
    """Recompute both cohorts and their pooled result from the actual ticket records."""
    profile = report["profile"]
    if (
        not isinstance(profile, str)
        or not profile
        or profile in {"control", "historical"}
    ):
        raise ValueError("An experimental profile is required")
    if report["protocol"] != gate.PROTOCOL or any(
        report[k] != frozen[k]
        for k in (
            "hardware",
            "source_sha256",
            "native_sha256",
            "fusion_sha256",
            "bundle_files",
        )
    ):
        raise ValueError(
            "The incumbent hardware, source, artifacts or workload differ"
        )
    expected = [
        (seed, name)
        for i, seed in enumerate(gate.SEEDS)
        for name in ((profile, "control") if i % 2 else ("control", profile))
    ]
    if [(a["seed"], a["profile"]) for a in report["arms"]] != expected or any(
        a["trial"]["seed"] != a["seed"] for a in report["arms"]
    ):
        raise ValueError("Missing, repeated or misordered seed and profile")
    seen = set()
    for arm in report["arms"]:
        for case in arm["trial"]["cases"]:
            requests = case["requests"]
            if case["passed"] and len(requests) != 2:
                raise ValueError("A successful ticket needs both API turns")
            for request in requests:
                ident = request.get("id")
                if not isinstance(ident, str) or not ident or ident in seen:
                    raise ValueError("A timed request ID is missing or reused")
                seen.add(ident)
    scores = summarize(report["arms"], frozen, profile)
    if report.get("cohorts") != scores:
        raise ValueError("Stored cohort totals differ from the case ledger")
    failures = []
    if report.get("timing_mode") == "loaded-diagnostic":
        failures.append(
            "Loaded diagnostic timings cannot qualify for promotion"
        )
    limit = 25 * report["hardware"]["cpu_cores"]
    for pair in report.get("discarded_pairs", []):
        seed = pair[-1]["seed"]
        order = [name for s, name in expected if s == seed]
        if (
            not 1 <= len(pair) <= 2
            or not order
            or [(a["seed"], a["profile"]) for a in pair]
            != [(seed, name) for name in order[: len(pair)]]
        ):
            raise ValueError("Invalid discarded pair order")
        cpu = pair[-1]["outside_cpu"]
        if (
            cpu["limit_cpu_pct"] != limit
            or cpu.get("contended") is not True
            or not contention(cpu["samples"], limit)
        ):
            raise ValueError(
                "An excluded seed pair requires measured external contention"
            )
        for arm in pair:
            if arm.get("warmup_passed") is not True or any(
                not case["passed"]
                for case in arm.get("trial", {}).get("cases", [])
            ):
                failures.append(
                    f"Discarded {arm['profile']} seed {seed} contains a quality failure"
                )
    if "oracle" in report and any(
        case.get("matched_control") is False
        for arm in report["oracle"]["arms"]
        for case in arm["cases"]
    ):
        failures.append(
            "A native continuation diverged from the frozen reference"
        )
    if profile == "resident-vector":
        oracle = report.get("oracle", {})
        arms = oracle.get("arms", [])
        if [a["name"] for a in arms] != [
            "control",
            "joint",
            "joint",
            "control",
        ]:
            failures.append(
                "Missing independent stable control or resident rollback oracle"
            )
        for arm in arms:
            if [c["kind"] for c in arm["cases"]] != [
                "match",
                "early-miss",
                "late-miss",
            ]:
                failures.append("Incomplete resident hit and rejection oracle")
            for case in arm["cases"]:
                state = case.get("state_comparison", {})
                if (
                    set(state)
                    != {"first_state", "continuation_state", "following_state"}
                    or not case.get("same_following_scores")
                    or any(
                        not x["position_equal"]
                        or x["different_targets"]
                        or not x["draft_equal"]
                        for x in state.values()
                    )
                ):
                    failures.append(
                        f"{arm['name']} {case['kind']} failed the stable state or score check"
                    )
    for a in report["arms"]:
        if "outside_cpu" in a:
            cpu = a["outside_cpu"]
            if (
                len(cpu["samples"]) < 2
                or cpu.get("sampling_error")
                or cpu.get("contended") is not False
                or cpu["limit_cpu_pct"] != limit
                or contention(cpu["samples"], limit)
            ):
                failures.append(
                    f"{a['profile']} seed {a['seed']} has invalid host CPU conditions"
                )
        if a.get("warmup_passed") is not True:
            failures.append(f"{a['profile']} seed {a['seed']} failed warmup")
    for name, group in scores.items():
        candidate = group[profile]
        if candidate["passed"] != candidate["requested"]:
            failures.append(
                f"{name} passed {candidate['passed']}/{candidate['requested']}"
            )
        for base in ("control", "historical"):
            floor = group[base]["correct_per_minute"] * gate.GAIN
            if candidate["correct_per_minute"] < floor:
                failures.append(
                    f"{name} {candidate['correct_per_minute']:.2f} correct jobs/min, {base} target {floor:.2f}"
                )
            if candidate["p95_job_s"] > group[base]["p95_job_s"]:
                failures.append(
                    f"{name} P95 {candidate['p95_job_s']:.3f}s exceeds {base} {group[base]['p95_job_s']:.3f}s"
                )
    return failures


def request_ids(report):
    """Collect request identifiers to reject copied trials masquerading as repeats."""
    return {
        req["id"]
        for arm in report["arms"]
        for case in arm["trial"]["cases"]
        for req in case["requests"]
        if req.get("id")
    }


def candidate_quality(timing, receipt, quality, proof, frozen):
    """Bind the independent grades to this candidate and preserve source-case passes."""
    incumbent_path = (
        gate.ROOT / "docs/evidence/m2max-candidate-release-source-quality.json"
    )
    inputs = proof["inputs_sha256"]
    if (
        inputs.get("four_client") != receipt["case_sha256"]
        or inputs.get("current_quality") != sha(incumbent_path)
        or quality.get("study_profile") != timing["profile"]
    ):
        raise ValueError(
            "Quality evidence must name this candidate, timing ledger and incumbent grades"
        )
    reference = dict(
        frozen,
        native_sha256=timing.get(
            "candidate_native_sha256", timing["native_sha256"]
        ),
        bundle_files=timing.get(
            "candidate_bundle_files", timing["bundle_files"]
        ),
    )
    _, failures = workload_lint.inspect_workloads(quality, reference)
    incumbent = json.loads(incumbent_path.read_bytes())

    def grades(report):
        result = {
            s["dataset"]: workload_lint.indexed(s["cases"])
            for s in report["suites"]["suites"]
        }
        result["BFCL"] = workload_lint.indexed(report["bfcl"]["cases"])
        return result

    current, observed = grades(incumbent), grades(quality)
    for name, cases in current.items():
        if cases.keys() != observed[name].keys():
            raise ValueError("Candidate and incumbent quality cases differ")
        for ident, prior in cases.items():
            after = observed[name][ident]
            if prior["passed"] and not after["passed"]:
                failures.append(f"{name}/{ident} lost an incumbent pass")
            elif name == "aider-python" and not (
                prior["passed"] or after["passed"]
            ):
                before_n, before_d = map(
                    int, prior["detail"].split()[0].split("/")
                )
                after_n, after_d = map(
                    int, after["detail"].split()[0].split("/")
                )
                if before_d != after_d or after_n < before_n:
                    failures.append(
                        f"{name}/{ident} passed {after_n}/{after_d} code assertions, incumbent {before_n}/{before_d}"
                    )
    return failures


def main():
    """Reject a putative uplift when either fresh attempt misses its floors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--repeat", type=Path)
    parser.add_argument("--quality", type=Path)
    args = parser.parse_args()
    try:
        frozen = json.loads(CONTROL.read_bytes())
        first, receipt = reviewed(args.evidence)
        failures = evaluate(first, frozen)
        if args.quality:
            quality, proof = reviewed(args.quality)
            failures.extend(
                "quality " + f
                for f in candidate_quality(
                    first, receipt, quality, proof, frozen
                )
            )
        else:
            failures.append(
                "Independently graded quality evidence for the same candidate is required"
            )
        if args.repeat:
            second, again = reviewed(args.repeat)
            if (
                first["profile"] != second["profile"]
                or receipt["inputs_sha256"] != again["inputs_sha256"]
            ):
                raise ValueError(
                    "Independent repetitions must measure the identical policy and artifacts"
                )
            if (
                receipt["case_sha256"] == again["case_sha256"]
                or not request_ids(first)
                or not request_ids(second)
                or request_ids(first) & request_ids(second)
            ):
                raise ValueError(
                    "Duplicate evidence or overlapping request IDs"
                )
            failures.extend("repeat " + f for f in evaluate(second, frozen))
        else:
            failures.append(
                "An independently repeated full crossover is required for promotion"
            )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Invalid additional-uplift evidence: {exc}", file=sys.stderr)
        return 2
    for failure in failures:
        print(failure)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
