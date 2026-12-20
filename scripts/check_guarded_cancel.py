"""AX-02/08. Replay queue cancellation, prefix identity and half-close recovery."""

import json
import sys
from pathlib import Path

import check_guarded_recovery as recovery
import guarded_cancel as study
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def grade(data):
    """Separate a reset that consumed inference from one rejected before prepare."""
    result = {
        name: dict(
            resets=0,
            prepared=0,
            executed=0,
            scope_retained=0,
            follow_cached_tokens=[],
            exact=0,
        )
        for name in ("control", "candidate")
    }
    peak = 0
    for info in [data["initial"], *(r["after"] for r in data["rows"])]:
        guard = info["guard"]
        require(
            info["live"] is True
            and info["starts"] == 1
            and info["failures"] == 0
            and guard["blocked"] is False
            and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30,
            "Reader lifecycle or memory changed",
        )
        peak = max(peak, guard["peak_bytes"])
    for i, (row, case) in enumerate(
        zip(data["rows"], study.cases(), strict=True)
    ):
        candidate = case[-1]
        require(row["case"] == list(case), "Case drift")
        arm = result["candidate" if candidate else "control"]
        for phase in ("owner", "reset", "follow"):
            item = row[phase]
            trace = item["trace"]
            expected_case, body, expected = study.fixture(i, phase)
            require(
                item["input_sha256"] == fingerprint(body)
                and trace["label"] == f"{i}-{phase}"
                and trace["phase"] == phase
                and trace.get("checked", False) is candidate
                and trace["prepared"] in (0, 1)
                and 0 <= trace["executed"] <= trace["prepared"],
                "Changed request or duplicate work",
            )
            if phase == "reset":
                require(
                    trace["status"] == 499
                    and trace["error"] == "client_disconnected"
                    and trace["outstanding"] == 0
                    and "wire" not in item
                    and (not trace["executed"] or trace["same_scope"] is False),
                    "Reset classification or scope isolation failure",
                )
                arm["resets"] += 1
                arm["prepared"] += trace["prepared"]
                arm["executed"] += trace["executed"]
            else:
                require(
                    trace["status"] == 200
                    and trace["error"] is None
                    and trace["executed"] == 1,
                    "Lost valid request",
                )
                recovery.grade(item, expected_case, expected)
                arm["exact"] += 1
                if phase == "owner":
                    require(
                        trace["pending"] == 2
                        and trace["ready"] is True
                        and trace["same_scope"] is False,
                        "No queued reset or unexpected scope reuse",
                    )
                else:
                    require(trace["outstanding"] == 0, "Outstanding permit")
                    arm["scope_retained"] += int(
                        trace["same_scope"] and trace["cache_requested"]
                    )
                    arm["follow_cached_tokens"].append(trace["cached_tokens"])
    candidate = result["candidate"]
    result["screen_pass"] = (
        candidate["resets"] == candidate["scope_retained"] == 4
        and candidate["prepared"] == candidate["executed"] == 0
        and candidate["exact"] == 8
        and result["control"]["prepared"] > 0
    )
    return dict(result, peak_bytes=peak, product_qualified=False)


def audit(path):
    """Require the previously matched guarded build and both measured Metal modules."""
    directory = path.parents[1]
    plan = read_plan(directory)
    status, digest = read_receipt(path, plan, sha(directory / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    previous = load(ROOT / plan["inputs"]["service_receipt"])
    matched = load(ROOT / plan["inputs"]["service_cases"])
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-guarded-cancel-v1"
        and plan["command"]
        == [".venv/bin/python", "-u", "scripts/guarded_cancel.py", "{output}"]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and previous["status"] == "complete"
        and previous["case_sha256"] == hashes["service_cases"]
        and all(hashes[k] == v for k, v in previous["inputs_sha256"].items())
        and all(
            sha(ROOT / plan["inputs"][k]) == v
            for k, v in hashes.items()
            if not plan["inputs"][k].startswith(".build/")
        )
        and hashes["cancel_driver"] == sha(Path(study.__file__))
        and hashes["libggml-metal.so"] == data["metal_sha256"]
        and hashes["cancel_grade"] == sha(Path(__file__))
        and hashes["peer"] == sha(Path(study.peer.__file__))
        and hashes["native_scheduler"] == data["scheduler"]
        and hashes["pack"] == study.guarded.pack.EXPERT[1]
        and hashes["ngram"] == study.guarded.pack.NGRAM[1]
        and data["host"] == receipt["hardware"] == matched["host"]
        and data["simulated_ram"] is True
        and data["startup"]["hardware"]
        == dict(data["host"], ram_bytes=16 << 30)
        and data["startup"]["status"] == "pass"
        and data["startup"]["id"] != matched["startup"]["id"]
        and data["startup"]["active"] == matched["startup"]["active"],
        "Unmatched guarded service",
    )
    return grade(data)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
