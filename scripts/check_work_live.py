"""Verify natural Work compaction and exact visible recall from a source run."""

import argparse
from pathlib import Path

from agent_32k_cases import sha
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt
from perf_journal import sha as file_sha
from screen_work_live import RECALL, RECEIPT, notes


def recall(data):
    """Require an actual summary before the independent recall turn."""
    rows = data["streams"]
    prompts = data["inputs"]
    excerpts = [sha(t) for t in notes()]
    require(
        2 <= len(prompts) <= len(excerpts) + 1
        and prompts == excerpts[: len(prompts) - 1] + [sha(RECALL)],
        "Wrong input sequence",
    )
    require(
        not data["blocked"]
        and data["recalled"] is True
        and data["visible"] is True
        and len(rows) >= len(prompts) + 1
        and all(
            type(row["prompt"]) is int
            and type(row["output"]) is int
            and row["prompt"] > 0
            and row["output"] > 0
            and row["prompt"] + row["output"] <= 32768
            for row in rows
        ),
        "Incomplete conversation",
    )
    summaries = [i for i, row in enumerate(rows) if row["summary"] is True]
    require(
        summaries
        and all(
            0 < i < len(rows) - 1
            and rows[i - 1]["summary"] is False
            and rows[i - 1]["prompt"] + rows[i - 1]["output"] >= 26214
            and rows[i]["output"] <= 2048
            and rows[i + 1]["summary"] is False
            and rows[i + 1]["prompt"] < rows[i - 1]["prompt"]
            for i in summaries
        ),
        "Missing pressure or no reduction after summary",
    )
    require(
        any(
            row["summary"] is False
            and row["exact_receipt"] is True
            and row["answer_sha256"] == sha(RECEIPT)
            for row in rows[summaries[-1] + 1 :]
        ),
        "No exact recall after the summary",
    )
    return dict(
        turns=len(prompts),
        summaries=len(summaries),
        peak_prompt=max(r["prompt"] for r in rows),
    )


def audit(path):
    """Reject missing receipts, pressure violations and changed fixtures."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, file_sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    review = load(study / "review.json")
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-work-live-v1"
        and review["attempts"].get(path.name) == file_sha(path / "receipt.json")
        and digest in review["evidence"].values()
        and all(
            receipt["inputs_sha256"][key]
            == file_sha(ROOT / plan["inputs"][key])
            for key in ("runner", "agent_32k_cases.py")
        ),
        "Unverified live trial",
    )
    data = load(path / "cases.json")
    active = data["startup"]["active"]
    guard = data["guard"]
    require(
        data["host"] == receipt["hardware"]
        and data["simulated_ram"] is True
        and data["startup"]["status"] == "pass"
        and active["weights"] == "GGUF UD-IQ1_S"
        and active["slots"] == 1
        and active["context"] == 32768
        and active["dflash"] is False
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Incorrect profile or guard",
    )
    return recall(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    print(audit(parser.parse_args().attempt))
