"""Regrade a paired 16 GiB tool screen from the pinned local BFCL slice."""

import sys
from pathlib import Path

import measure_mac_tools as tools
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import load


def regrade(arm, examples):
    """Reject incomplete, out-of-budget, reordered or mismatched tool grades."""
    guard = arm["guard"]
    active = arm["startup"]["active"]
    native = arm["name"] == "q4-reference"
    require(
        "error" not in arm
        and arm["startup"]["status"] == "pass"
        and active["context"] == 32768
        and active["engine_provider"]
        == ("nanoattention-metal" if native else "llama-cpp")
        and active["weights"] == ("MLX Q4" if native else "GGUF UD-IQ1_S")
        and active["dflash"] is (arm["name"] == "iq1-draft")
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == (48 if native else 12) << 30,
        "Wrong reader or memory admission",
    )
    passed = set()
    for row, (key, body, expected) in zip(arm["cases"], examples, strict=True):
        require(
            row["id"] == key
            and row["input_sha256"] == fingerprint(dict(body, stream=False)),
            "Changed BFCL request",
        )
        batch = [("", name, args) for name, args in row["actions"]]
        reason = tools.grade(batch, expected)
        if row["reason"] == "no-tool-finish":
            require(not row["passed"], "Missing tool finish")
            continue
        require(
            row["reason"] == reason and row["passed"] is (reason == "pass"),
            "Grade mismatch",
        )
        if row["passed"]:
            passed.add(key)
    return passed


def compare(data):
    """Compare paired outcomes instead of subtracting aggregate percentages."""
    require(
        data["revision"] == tools.REVISION
        and [a["name"] for a in data["arms"]]
        == ["iq1-compact", "iq1-draft", "q4-reference"],
        "Wrong comparison",
    )
    examples = list(tools.items())
    require(len(examples) == 25, "Expected all 25 questions")
    scores = [regrade(arm, examples) for arm in data["arms"]]
    for arm, passed in zip(data["arms"], scores, strict=True):
        print(
            arm["name"],
            len(passed),
            "/ 25",
            "lost vs Q4",
            sorted(scores[2] - passed),
            "recovered vs Q4",
            sorted(passed - scores[2]),
        )
    print("Draft losses vs compact", sorted(scores[0] - scores[1]))


if __name__ == "__main__":
    compare(load(Path(sys.argv[1])))
