"""AX-01/05. Regrade the guarded worker without inheriting a research score."""

import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import check_compiled_fields as base
import measure_guarded_mma as guarded
import screen_quantized_peers as peers
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha

from evoninfer import hardware, memory


def run(path):
    """Run only the unmeasured quality cohorts on a fresh isolated worker."""
    host = hardware.identity()
    require(
        not path.exists()
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38
        and host["ram_bytes"] == 96 << 30
        and memory.pressure() == 1,
        "Unexpected host or output",
    )
    data = dict(host=host, simulated_ram=True, tools=[])
    save(path, data)
    guarded.pack.verify(guarded.EXPERT, guarded.pack.EXPERT)
    guarded.pack.verify(guarded.NGRAM, guarded.pack.NGRAM)
    os.environ["SCREEN_MAC16"] = "iq1-compact"
    with guarded.warm.study.screen_mac16.server(
        guarded.__file__, 16, False, data, expected_draft=False
    ) as client:

        def check():
            guard = (
                client.get("/nano/diagnostics")
                .raise_for_status()
                .json()["memory_guard"]
            )
            data["guard"] = guard
            require(
                not guard["blocked"]
                and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30
                and memory.pressure() == 1,
                "Memory guard",
            )

        try:
            with patch.object(peers, "KINDS", ()):
                base.trial.measure(
                    client, {}, data, lambda: save(path, data), check, full=True
                )
            data["metal_sha256"] = guarded.warm.verify(guarded.FOLDER, 2048)
        finally:
            save(path, data)


def audit(path):
    """Keep positive accuracy and negative safety as distinct mandatory gates."""
    study = path.parents[1]
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    guard = data["guard"]
    prior = load(ROOT / plan["inputs"]["matched_receipt"])
    matched = load(ROOT / plan["inputs"]["matched_cases"])
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-guarded-tools-v1"
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/guarded_tool_cohort.py",
            "{output}",
        ]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and prior["status"] == "complete"
        and prior["case_sha256"] == hashes["matched_cases"]
        and all(hashes[k] == v for k, v in prior["inputs_sha256"].items())
        and all(
            sha(ROOT / plan["inputs"][k]) == v
            for k, v in hashes.items()
            if not plan["inputs"][k].startswith(".build/")
        )
        and hashes["quality_runner"] == sha(Path(__file__))
        and hashes["libggml-metal.so"] == data["metal_sha256"]
        and hashes["pack"] == guarded.pack.EXPERT[1]
        and hashes["ngram"] == guarded.pack.NGRAM[1]
        and data["host"] == receipt["hardware"] == matched["host"]
        and data["simulated_ram"] is True
        and data["startup"]["hardware"]
        == dict(data["host"], ram_bytes=16 << 30)
        and data["startup"]["status"] == "pass"
        and data["startup"]["id"] != matched["startup"]["id"]
        and data["startup"]["active"] == matched["startup"]["active"]
        and not guard["blocked"]
        and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30,
        "Unbound guarded first-call cohort",
    )
    for k in ("data", "answers", "negative"):
        require(
            sha(ROOT / plan["inputs"][k]) == hashes[k], "Changed BFCL source"
        )
    expected = base.gate.cohort()
    require(
        len(expected) == len(data["tools"]) == 200
        and len(data["negatives"]) == 30,
        "Incomplete first-call run",
    )
    for row, (key, body, answer) in zip(data["tools"], expected, strict=True):
        require(
            row["id"] == key
            and row["fixture_sha256"] == fingerprint(body)
            and row["input_sha256"] == fingerprint(dict(body, stream=False))
            and row["reason"] == base.gate.verdict(row, answer),
            "Unmatched first response",
        )
    score = base.policy.verify(data["tools"], expected, data["score"], hashes)
    negatives = base.negatives(data["negatives"], base.trial.holdout())
    raw = base.raw_failures(data["negatives"])
    blocked = base.blocked(data["negatives"])
    errors = [
        row["id"] for row in data["tools"] + data["negatives"] if "error" in row
    ]
    lengths = [
        row["id"] for row in data["tools"] if row.get("finish") == "length"
    ]
    refusals = [
        row["id"]
        for row in data["tools"]
        if row.get("finish") == "stop" and not row.get("tool_calls")
    ]
    return dict(
        score=score,
        negatives=negatives,
        raw_negative=raw,
        intercepted=blocked,
        positive_truncations=lengths,
        false_refusals=refusals,
        errors=errors,
        peak_bytes=guard["peak_bytes"],
        product_qualified=False,
        cohort_pass=score["eligible"]
        and negatives["eligible"]
        and not any(
            [lengths, errors, raw["unwanted"], raw["truncated"], blocked]
        ),
    )


if __name__ == "__main__":
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
