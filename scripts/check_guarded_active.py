"""AX-02/05/08. Verify real in-flight resets, clean restart and scoped reuse."""

import json
import sys
from pathlib import Path

import check_guarded_recovery as recovery
import guarded_active as study
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def opening(wire, chat):
    """Allow only an empty public opening and optional processing comments."""
    if chat:
        blocks = [b for b in wire[:-2].split("\n\n") if b != ": processing"]
        require(
            wire.endswith("\n\n")
            and len(blocks) == 1
            and blocks[0].startswith("data: ")
            and "\n" not in blocks[0],
            "Unexpected chat envelope",
        )
        frame = json.loads(blocks[0][6:])
        require(
            "error" not in frame
            and frame["choices"]
            == [dict(index=0, delta=dict(role="assistant"), finish_reason=None)]
            and "usage" not in frame,
            "Unexpected chat content",
        )
    else:
        frames = recovery.events(wire, False)
        require(
            [f["type"] for f in frames]
            == ["response.created", "response.in_progress"]
            and frames[0]["response"] == frames[1]["response"]
            and frames[0]["response"]["status"] == "in_progress"
            and frames[0]["response"]["output"] == []
            and frames[0]["response"]["usage"] is None,
            "Unexpected Responses content",
        )


def grade(data):
    """Require every valid reply, not just the fastest recovery."""
    reports = {
        name: dict(abort_ms=[], settled_ms=[], frames=[], reused=[], exact=0)
        for name in ("control", "candidate")
    }
    initial = data["initial"]
    require(
        initial["live"] and initial["starts"] == 1 and initial["failures"] == 0,
        "Invalid startup",
    )
    peak = 0
    for i, (row, case) in enumerate(
        zip(data["rows"], study.cases(), strict=True)
    ):
        require(row["case"] == list(case), "Changed arm")
        report = reports["candidate" if case[2] else "control"]
        for phase in study.PHASES:
            item = row[phase]
            spec, body, expected = study.fixture(i, phase)
            trace = item["trace"]
            info = item["after"]
            guard = info["guard"]
            peak = max(peak, guard["peak_bytes"])
            require(
                item["input_sha256"] == fingerprint(body)
                and item["status"] == 200
                and trace["label"] == f"{i}-{phase}"
                and trace["phase"] == phase
                and trace["fast"] is case[2]
                and trace["executed"] == 1
                and trace["content_frames"] > 0
                and not trace["active"]
                and trace["outstanding"] == 0
                and trace["first_ns"]
                <= trace["execution_end_ns"]
                <= trace["done_ns"]
                and trace["same_scope"] is (phase in ("cancel", "reuse"))
                and info["starts"] == i + 1 + int(phase in ("recover", "reuse"))
                and info["live"] is (phase != "cancel")
                and info["failures"] == i + int(phase != "prime")
                and guard["blocked"] is False
                and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30,
                "Invalid request, lifecycle or guard",
            )
            if phase == "cancel":
                opening(item["wire"], case[1] == "agent")
                require(
                    trace["status"] == 499
                    and trace["error"] == "client_disconnected"
                    and trace["finish"] is None
                    and trace["aborts"] == 1
                    and trace["active_at_abort"]
                    and trace["live_at_abort"]
                    and trace["writes_before"] == trace["writes_after"]
                    and "cached_tokens" not in trace
                    and trace["first_ns"]
                    <= item["reset_ns"]
                    <= trace["abort_ns"]
                    <= trace["execution_end_ns"],
                    "Missing active cancellation",
                )
                report["frames"].append(trace["content_frames"])
                for key, field in (
                    ("abort_ms", "abort_ns"),
                    ("settled_ms", "done_ns"),
                ):
                    report[key].append((trace[field] - item["reset_ns"]) / 1e6)
                continue
            require(
                trace["status"] == 200
                and trace["finish"] == "stop"
                and trace["error"] is None
                and trace["aborts"] == 0,
                "Incomplete intact request",
            )
            recovery.grade(item, spec, expected)
            report["exact"] += 1
            if phase == "recover":
                require(
                    trace["cached_tokens"] == 0
                    and item["metal_sha256"] == data["metal_sha256"],
                    "Stale recovery or changed reader",
                )
            elif phase == "reuse":
                require(trace["cached_tokens"] > 0, "No reuse on same scope")
                report["reused"].append(trace["cached_tokens"])
    control, candidate = reports["control"], reports["candidate"]
    reports["screen_pass"] = (
        all(
            x < 250 and x < y
            for x, y in zip(
                candidate["abort_ms"], control["abort_ms"], strict=True
            )
        )
        and max(candidate["settled_ms"]) < 5000
    )
    return dict(reports, peak_bytes=peak, product_qualified=False)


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
        and plan["workload"] == "mac16-guarded-active-v1"
        and plan["command"]
        == [".venv/bin/python", "-u", "scripts/guarded_active.py", "{output}"]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and previous["status"] == "complete"
        and previous["case_sha256"] == hashes["service_cases"]
        and previous["inputs_sha256"]["api.py"] == hashes["original_api"]
        and hashes["api.py"]
        == "328631bf33eb042c50c3523efea7b0717887b71d850de418efc994ca47c2f9fe"
        and all(
            hashes[k] == v
            for k, v in previous["inputs_sha256"].items()
            if k != "api.py"
        )
        and all(
            sha(ROOT / plan["inputs"][k]) == v
            for k, v in hashes.items()
            if not plan["inputs"][k].startswith(".build/")
        )
        and hashes["active_driver"] == sha(Path(study.__file__))
        and hashes["libggml-metal.so"] == data["metal_sha256"]
        and hashes["active_grade"] == sha(Path(__file__))
        and hashes["stream_wait"] == sha(Path(study.stream_wait.__file__))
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
