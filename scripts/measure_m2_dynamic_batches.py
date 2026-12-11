"""Estimate GPU throughput required by a four-lane Agent scheduler with client feedback."""

import argparse
import json
from pathlib import Path

import performance_lint as gate
from check_m2_uplift import reviewed
from measure_m2_agent import CONTROL
from perf_journal import save, sha
from score_agent_trials import pool_trials

RATES = (1.25, 1.5, 2.0, 4.0)
CASES = ((0, 0), (2, 0), (2, 2), (10, 2))


def replay(jobs, cold, lanes, rate, lag_ms, wait_ms):
    """Submit one real turn at a time per client and replace each completed ticket."""
    ready = [(0.0, job, 0) for job in range(4)]
    root_ready = False
    next_job = 4
    now = 0.0
    groups = []
    while ready:
        ready.sort()
        now = max(now, ready[0][0])
        if not root_ready:
            members = [next(r for r in ready if r[1] == cold)]
            root_ready = True
        else:
            # A batch launches early only if all lanes arrive by the deadline.
            waiting = [r for r in ready if r[0] <= now]
            if len(waiting) < lanes:
                deadline = now + wait_ms / 1000
                if len(ready) >= lanes:
                    deadline = min(deadline, ready[lanes - 1][0])
                now = max(now, deadline)
            members = [r for r in ready if r[0] <= now][:lanes]
        group = [jobs[job][turn] for _, job, turn in members]
        start = now
        # Even ideal batching cannot run an individual phase faster than its measured time.
        for phase in ("prefill", "decode"):
            lengths = [r[phase] for r in group]
            now += max(max(lengths), sum(lengths) / rate)
        groups.append(
            dict(requests=[r["id"] for r in group], start_s=start, end_s=now)
        )
        for member in members:
            ready.remove(member)
            _, job, turn = member
            if turn == 0:
                ready.append((now + lag_ms / 1000, job, 1))
            elif next_job < len(jobs):
                ready.append((now + lag_ms / 1000, next_job, 0))
                next_job += 1
    return now, groups


def requests(trial):
    """Check the eight genuine transactions and identify the unique uncached first turn."""
    cases = sorted(trial["cases"], key=lambda c: c["index"])
    if [c["index"] for c in cases] != list(range(8)) or trial["clients"] != 4:
        raise ValueError("Expected eight ordered jobs for four clients")
    jobs, cold = [], []
    seen = set()
    for c in cases:
        if not c["passed"] or len(c["requests"]) != 2:
            raise ValueError(
                "Two successful HTTP turns are required per ticket"
            )
        turns = []
        for turn, r in enumerate(c["requests"]):
            m = r["metrics"]
            if not r["traced"] or r["id"] in seen:
                raise ValueError("Untraced or repeated API request")
            seen.add(r["id"])
            width = m["new_prefill_tokens"]
            if width > 512 and turn == 0:
                cold.append(c["index"])
            elif not 29 <= width <= 34:
                raise ValueError(
                    "Measured warm continuation differs from this protocol"
                )
            if min(m["prefill_seconds"], m["decode_seconds"]) <= 0:
                raise ValueError("Missing native phase duration")
            turns.append(
                dict(
                    id=r["id"],
                    prefill=m["prefill_seconds"],
                    decode=m["decode_seconds"],
                )
            )
        jobs.append(turns)
    if len(cold) != 1 or cold[0] not in range(4):
        raise ValueError("Expected a single first-wave cold root")
    return jobs, cold[0]


def analyze(trial):
    """Calibrate every modeled delta to a serial replay with the same client turnaround."""
    jobs, cold = requests(trial)
    out = dict(
        seed=trial["seed"],
        observed_wall_s=trial["wall_s"],
        cold_ticket=cold,
        native_cold_s=jobs[cold][0]["prefill"],
        scenarios={},
    )
    for lag, wait in CASES:
        serial, _ = replay(jobs, cold, 1, 1, lag, 0)
        for rate in RATES:
            batched, groups = replay(jobs, cold, 4, rate, lag, wait)
            ids = [i for g in groups for i in g["requests"]]
            if len(ids) != 16 or len(set(ids)) != 16:
                raise ValueError(
                    "A scheduler duplicated or omitted a measured request"
                )
            row = dict(
                serial_native_s=serial,
                batched_native_s=batched,
                modeled_wall_s=trial["wall_s"] + batched - serial,
                group_sizes=[len(g["requests"]) for g in groups],
            )
            if lag == 2 and wait == 2 and rate == 2:
                row["groups"] = groups
            out["scenarios"][f"lag{lag}_wait{wait}_rate{rate:g}"] = row
    return out


def main():
    """Pool the prespecified scenarios on two independently reviewed, fully correct services."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loaded", required=True, type=Path)
    parser.add_argument("--argument", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    frozen = json.loads(CONTROL.read_bytes())
    report = dict(hardware=frozen["hardware"], studies={})
    for name, path in (
        ("source_trace", args.loaded),
        ("verified_argument", args.argument),
    ):
        data, _ = reviewed(path)
        arms = [a for a in data["arms"] if a["profile"] == "argument-block"]
        if (
            data["hardware"] != frozen["hardware"]
            or tuple(a["seed"] for a in arms) != gate.SEEDS
            or any(not a["warmup_passed"] for a in arms)
        ):
            raise ValueError(
                "Incomplete source cohorts, warmups or mismatched hardware"
            )
        trials = [a["trial"] for a in arms]
        pool_trials(trials, frozen)
        runs = [analyze(t) for t in trials]
        study = dict(source_sha256=sha(path), arms=runs, cohorts={})
        for cohort, seeds in {**gate.GROUPS, "pooled": gate.SEEDS}.items():
            control = {
                "trials": [v for v in frozen["trials"] if v["seed"] in seeds]
            }
            baseline = pool_trials(
                [t for t in trials if t["seed"] in seeds], control
            )
            historic = pool_trials(
                [v["fused"] for v in control["trials"]], control
            )
            selected = [a for a in runs if a["seed"] in seeds]
            study["cohorts"][cohort] = dict(
                observed_correct_per_min=baseline["correct_per_minute"],
                historical_target=1.4 * historic["correct_per_minute"],
                cases=baseline["passed"],
                modeled_correct_per_min={
                    k: 60
                    * baseline["passed"]
                    / sum(a["scenarios"][k]["modeled_wall_s"] for a in selected)
                    for k in selected[0]["scenarios"]
                },
            )
        report["studies"][name] = study
        save(args.output, report)


if __name__ == "__main__":
    main()
