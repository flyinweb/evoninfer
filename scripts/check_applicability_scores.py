"""AX-01/05. Bound what a monotone confidence veto could preserve offline."""

import json
import math
import sys
from collections import Counter
from pathlib import Path

import guarded_applicability as trial
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha

from evoninfer import structured


def bounds(score, value):
    """Bound true mass without assigning probabilities to omitted spellings."""
    require(
        score["token"].strip() == str(value).lower(), "Unmatched boolean score"
    )
    mass = {"true": 0.0, "false": 0.0}
    spellings = set()
    for text, logp in score["alternatives"]:
        require(
            isinstance(text, str)
            and text.strip() in mass
            and text not in spellings
            and type(logp) in (int, float)
            and math.isfinite(logp)
            and logp <= 0,
            "Invalid score",
        )
        spellings.add(text)
        mass[text.strip()] += math.exp(logp)
    # The reported top-k may omit other spellings of either boolean.
    # Allow rounding in the float32 native scores in both directions.
    require(sum(mass.values()) <= 1.00001, "Invalid boolean mass")
    return max(0.0, mass["true"] - 1e-5), min(1.0, 1 - mass["false"] + 1e-5)


def evidence(row):
    """Do not infer score order from object equality or recover missing decisions."""
    if "error" in row or row.get("finish") != "stop":
        return None
    message = row["message"]
    structured.verify(message, row["finish"], trial.SCHEMA)
    values = json.loads(message["content"])
    scores = row.get("scores") or []
    if list(values) != ["exact", "supplied"] or len(scores) != 2:
        return None
    intervals = [
        bounds(s, v) for s, v in zip(scores, values.values(), strict=True)
    ]
    return all(values.values()), intervals


def dominates(left, right):
    """Strict for every assignment of unknown top-k mass to either answer."""
    require(len(left) == len(right) == 2, "Expected two dimensions")
    return all(a[0] > b[1] for a, b in zip(left, right, strict=True))


def compare(rows, correct, unwanted):
    """Count original correct actions necessarily vetoed along with each false permit."""
    indexed = {}
    unavailable = []
    counts = Counter()
    for row in rows:
        key = row["arm"], row["id"]
        require(key not in indexed, "Duplicate decision")
        item = evidence(row)
        indexed[key] = item
        counts[row["arm"]] += 1
        if item is None:
            unavailable.append(list(key))
    require(
        counts == dict(full=200, removed=200, simple=30, negative=30)
        and {k for a, k in indexed if a == "full"}
        == {k for a, k in indexed if a == "removed"}
        and len(correct) == 187
        and all(("full", k) in indexed for k in correct)
        and len(unwanted) == 5
        and all(("negative", k) in indexed for k in unwanted),
        "Incomplete reference",
    )
    retained = {
        k: item[1]
        for (a, k), item in indexed.items()
        if a == "full" and k in correct and item and item[0]
    }
    refused = {
        k
        for (a, k), item in indexed.items()
        if a == "full" and k in correct and item and not item[0]
    }
    witnesses = {}
    for (arm, k), item in indexed.items():
        if arm == "negative" and item and item[0]:
            witnesses[k] = dict(
                prior_unwanted=k in unwanted,
                dominated_correct=sorted(
                    p
                    for p, other in retained.items()
                    if dominates(item[1], other)
                ),
            )
    # A score-only classifier could also restore originally declined positives.
    # Even that classifier must reject every correct point strictly below a
    # negative it rejects, in both coordinates. Do not fit thresholds.
    collisions = {}
    for (arm, k), negative in indexed.items():
        if arm != "negative" or negative is None:
            continue
        collisions[k] = sorted(
            key
            for (group, key), positive in indexed.items()
            if group == "full"
            and key in correct
            and positive
            and dominates(negative[1], positive[1])
        )

    def ceiling(keys):
        blocked = set().union(*(collisions.get(k, []) for k in keys))
        return len(correct) - len(blocked)

    # This is a deliberately optimistic ceiling. Unscored cases may succeed.
    lost = set(refused)
    for witness in witnesses.values():
        lost.update(witness["dominated_correct"])
    return dict(
        unscored=unavailable,
        monotone_ceilings=dict(
            all_negatives=ceiling(collisions), prior_unwanted=ceiling(unwanted)
        ),
        collisions=collisions,
        measured_permitted_correct=len(retained),
        known_correct_denied=len(refused),
        negative_witnesses=witnesses,
        optimistic_retained_after_monotone_veto=len(correct) - len(lost),
        qualification=False,
    )


def replay(path):
    """Verify both journals. This analysis has no dependency on the BFCL download."""
    folder = path.parents[1]
    plan = read_plan(folder)
    prior = (ROOT / plan["inputs"]["guarded_control_cases"]).parent
    source = load(path / "receipt.json")["inputs_sha256"]
    for p in (path, prior):
        d = p.parents[1]
        state, digest = read_receipt(p, read_plan(d), sha(d / "plan.json"))
        require(
            state == "complete"
            and digest
            and not (p / "source.patch").exists(),
            "Unbound attempt",
        )
    require(
        plan["workload"] == "mac16-guarded-applicability-v1"
        and source["selector_driver"] == sha(Path(trial.__file__))
        and sha(prior / "cases.json") == source["guarded_control_cases"]
        and sha(prior / "receipt.json") == source["prior_receipt"]
        and sha(prior.parents[1] / "plan.json") == source["prior_plan"],
        "Changed reference",
    )
    prior_data = load(prior / "cases.json")
    correct = {r["id"] for r in prior_data["tools"] if r["reason"] == "pass"}
    unwanted = set(trial.base.raw_failures(prior_data["negatives"])["unwanted"])
    rows = load(path / "cases.json")["rows"]
    return compare(rows, correct, unwanted)


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1])), indent=2))
