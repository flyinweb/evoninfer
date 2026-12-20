"""AX-04/05. Require one closed failure and one fresh typed answer per reader exit."""

import json
import sys
from pathlib import Path

import check_guarded_recovery as recovery
import guarded_reader_exit as study
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha


def interrupted(row, route, stream, error_code):
    """Reject a silent disconnect, partial output or any apparent success."""
    require("transport_error" not in row, "client did not receive a failure")
    wire = row["wire"]
    if not stream:
        error = json.loads(wire)
        require(
            row["status"] == 502
            and set(error) == {"error"}
            and error["error"]["type"] == "server_error"
            and error["error"]["message"]
            == "Inference or local service unavailable"
            and error["error"]["param"] is None
            and error["error"]["code"] == error_code
            and set(error["error"]) == {"type", "message", "param", "code"},
            "unframed or unsafe HTTP error",
        )
        return
    require(
        row["status"] == 200 and wire.endswith("\n\n"), "missing SSE boundary"
    )
    blocks = [b for b in wire[:-2].split("\n\n") if b != ": processing"]
    require(
        blocks[-1] == "data: [DONE]"
        and blocks[-2].startswith("event: error\ndata: ")
        and json.loads(blocks[-2].removeprefix("event: error\ndata: "))
        == {
            "error": {
                "message": "Inference interrupted",
                "type": "server_error",
            }
        },
        "missing terminal error",
    )
    if route == "/v1/chat/completions":
        require(
            len(blocks) == 3 and blocks[0].startswith("data: "),
            "unexpected chat data",
        )
        first = json.loads(blocks[0][6:])
        require(
            first["choices"]
            == [dict(index=0, delta=dict(role="assistant"), finish_reason=None)]
            and "error" not in first,
            "chat output before error",
        )
    else:
        frames = recovery.events("\n\n".join(blocks[:-2]) + "\n\n", False)
        require(
            [f["type"] for f in frames]
            == ["response.created", "response.in_progress"]
            and frames[0]["response"] == frames[1]["response"]
            and frames[0]["response"]["output"] == []
            and frames[0]["response"]["status"] == "in_progress",
            "response output before error",
        )


def grade(data, error_code="server_error"):
    """Distinguish internal worker death from API replacement and request replay."""
    initial = data["initial"]
    require(
        initial["live"] is True
        and initial["starts"] == 1
        and initial["failures"] == 0,
        "initial reader",
    )
    peak = 0
    for info in [initial] + [r["after"] for r in data["rows"]]:
        guard = info["guard"]
        require(
            guard["blocked"] is False
            and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30,
            "memory guard",
        )
        peak = max(peak, guard["peak_bytes"])
    errors = []
    for i, (row, case) in enumerate(
        zip(data["rows"], study.cases(), strict=True)
    ):
        route, stream, kind, fault = case
        body, expected = study.fixture(i, case)
        require(
            row["case"] == list(case)
            and row["input_sha256"] == fingerprint(body),
            "unmatched case",
        )
        trace = dict(index=i, executions=1, streams=1)
        if fault:
            trace.update(content_seen=True, exit_code=-9)
        after = row["after"]
        require(
            fingerprint(trace) == fingerprint(row["trace"])
            and after["live"] is (not fault)
            and after["starts"] == 1 + (i + 1) // 2
            and after["failures"] == 1 + i // 2
            and row.get("metal_sha256")
            == (None if fault else data["metal_sha256"]),
            "reader lifecycle or replay mismatch",
        )
        try:
            if fault:
                interrupted(row, route, stream, error_code)
            else:
                recovery.grade(row, (route, stream, kind, "recover"), expected)
        except (
            ValueError,
            TypeError,
            IndexError,
            KeyError,
            AttributeError,
        ) as exc:
            errors.append(dict(index=i, reason=str(exc)[:100]))
    return dict(
        confirmed_exits=4,
        reader_starts=5,
        executions=8,
        failures=errors,
        closed_errors=4 - sum(e["index"] % 2 == 0 for e in errors),
        exact_recoveries=4 - sum(e["index"] % 2 == 1 for e in errors),
        peak_bytes=peak,
        exit_gate_pass=not errors,
        product_qualified=False,
    )


def audit(path):
    """Check the frozen evidence and identities of the reader and driver."""
    directory = path.parents[1]
    plan = read_plan(directory)
    status, digest = read_receipt(path, plan, sha(directory / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    matched = load(ROOT / plan["inputs"]["matched_cases"])
    reference = load(ROOT / plan["inputs"]["matched_receipt"])
    require(
        status == "complete"
        and digest
        and plan["workload"]
        in ("mac16-guarded-exit-v1", "mac16-guarded-exit-code-v1")
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/guarded_reader_exit.py",
            "{output}",
        ]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and reference["status"] == "complete"
        and reference["case_sha256"] == hashes["matched_cases"]
        and all(hashes[k] == v for k, v in reference["inputs_sha256"].items())
        and all(
            sha(recovery.recorded_source(path, k, plan)) == v
            for k, v in hashes.items()
            if not plan["inputs"][k].startswith(".build/")
        )
        and hashes["exit_driver"] == sha(Path(study.__file__))
        and hashes["libggml-metal.so"] == data["metal_sha256"]
        and hashes["pack"] == study.guarded.pack.EXPERT[1]
        and hashes["ngram"] == study.guarded.pack.NGRAM[1]
        and data["host"] == receipt["hardware"] == matched["host"]
        and data["simulated_ram"] is True
        and data["startup"]["hardware"]
        == dict(data["host"], ram_bytes=16 << 30)
        and data["startup"]["status"] == "pass"
        and data["startup"]["id"] != matched["startup"]["id"]
        and data["startup"]["active"] == matched["startup"]["active"],
        "unbound exit run",
    )
    if plan["workload"] == "mac16-guarded-exit-v1":
        require(
            path.name == "20261220T000745Z-dcd4d6d6", "unknown historical run"
        )
        return grade(data, "invalid_request")
    control = load(ROOT / plan["inputs"]["exit_control"])["inputs_sha256"]
    require(
        {k for k, v in control.items() if hashes[k] != v}
        == {"http", "recovery_grade"},
        "unmatched runtime",
    )
    return grade(data)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
