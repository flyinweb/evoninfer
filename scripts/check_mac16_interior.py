"""Compare the fixed-cap AX-02 candidate with its predeclared sequential control."""

import json
import sys
from pathlib import Path

from check_agent_32k import require
from check_mac16_checkpoints import audit
from measure_mac16_interior import CONTROL, STUDY
from perf_journal import ROOT, load, sha


def compare(control, candidate):
    """Check placement effects per workload with no averaging across task types."""
    results = {}
    for kind in ("agent", "code"):
        before = control["workloads"][kind]["jobs"]
        after = candidate["workloads"][kind]["jobs"]
        old = before["fork"]["admission"]
        new = after["fork"]["admission"]
        require(
            old["common"] == new["common"]
            and old["eligible"] == new["eligible"],
            "Change in fork input",
        )
        gained = new["past"] - old["past"]
        same_restart = (
            before["restart"]["admission"]["past"]
            == after["restart"]["admission"]["past"]
        )
        preserved = (
            before["repeat"]["admission"]["past"]
            <= after["repeat"]["admission"]["past"]
        )
        qualifies = (
            gained >= 8192
            and old["past"] < new["selected"] == new["past"] <= new["common"]
            and same_restart
            and preserved
            and "wall_s" in after["fork"]
            and after["fork"]["wall_s"] < before["fork"]["wall_s"]
        )
        results[kind] = dict(
            qualifies=qualifies,
            recovered_tokens=gained,
            same_restart=same_restart,
            preserved_repeat=preserved,
            selected=new["selected"],
            remaining_replay=new["eligible"] - new["past"],
        )
    return dict(
        workloads=results,
        broader_trial=control["complete_grades"]
        and candidate["complete_grades"]
        and all(r["qualifies"] for r in results.values()),
    )


def check(path):
    """Verify the original binary identities, reference evidence and disk boundary."""
    control = audit(CONTROL)
    candidate = audit(path, STUDY, "mac16-interior-checkpoint-v1")
    original = load(CONTROL / "receipt.json")["inputs_sha256"]
    changed = load(path / "receipt.json")["inputs_sha256"]
    plan = load(STUDY / "plan.json")
    for key in (
        "control_receipt",
        "control_cases",
        "control_plan",
        "placement",
        "candidate",
        "audit",
    ):
        require(
            sha(ROOT / plan["inputs"][key]) == changed[key],
            "Changed reference or candidate",
        )
    require(
        {k for k in original if original[k] != changed[k]}
        == {"libllama-server-impl.dylib"},
        "Unmatched reader inputs",
    )
    a, b = [load(d / "cases.json") for d in (CONTROL, path)]
    for left, right in zip(a["cases"], b["cases"], strict=True):
        require(
            left["calls"][0]["input_sha256"]
            == right["calls"][0]["input_sha256"],
            "Different request bodies",
        )
        require(left["disk"] == right["disk"], "Changed private storage")
    return dict(decision=compare(control, candidate), candidate=candidate)


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2))
