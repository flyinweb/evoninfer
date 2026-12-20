"""AX-05. Grade exact, typed, post-fault answers including full SSE boundaries."""

import json
import sys
from collections import Counter
from pathlib import Path

import guarded_recovery as study
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, sha

from evoninfer import structured


def events(wire, chat):
    """Accept complete SSE records only. Keepalive comments carry no payload."""
    require(wire.endswith("\n\n"), "incomplete SSE")
    blocks = [b for b in wire[:-2].split("\n\n") if b != ": processing"]
    if chat:
        require(blocks.pop() == "data: [DONE]", "missing chat terminator")
    frames = []
    for index, block in enumerate(blocks):
        lines = block.split("\n")
        require(
            len(lines) == (1 if chat else 2) and lines[-1].startswith("data: "),
            "invalid event",
        )
        item = json.loads(lines[-1][6:])
        require("error" not in item, "stream error")
        if not chat:
            require(
                item["sequence_number"] == index
                and lines[0] == "event: " + item["type"],
                "out of order",
            )
        frames.append(item)
    return frames


def chat_result(wire, stream, finish):
    """Reject disabled proposals even when a later frame looks complete."""
    if not stream:
        obj = json.loads(wire)
        structured.verify_result(obj, study.RESULT)
        (choice,) = obj["choices"]
        require(choice["finish_reason"] == finish, "chat finish")
        return choice["message"]["content"], obj["usage"]["completion_tokens"]
    frames = events(wire, True)
    require(
        len({f["id"] for f in frames}) == 1 and frames[-1]["choices"] == [],
        "chat envelope",
    )
    text = ""
    ended = None
    for frame in frames[:-1]:
        structured.verify_chunk(frame["choices"], ended)
        (choice,) = frame["choices"]
        text += choice["delta"].get("content") or ""
        ended = choice["finish_reason"]
    require(ended == finish, "chat stream finish")
    return text, frames[-1]["usage"]["completion_tokens"]


def response_result(wire, stream, finish):
    """Check message state and every redundant copy of the emitted text."""
    status = "completed" if finish == "stop" else "incomplete"
    if stream:
        frames = events(wire, False)
        names = [frame["type"] for frame in frames]
        require(
            names[:4]
            == [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
            ]
            and names[-4:]
            == [
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response." + status,
            ]
            and all(n == "response.output_text.delta" for n in names[4:-4]),
            "unexpected response events",
        )
        obj = frames[-1]["response"]
    else:
        obj = json.loads(wire)
    require(
        obj["status"] == status
        and obj["error"] is None
        and obj["tool_choice"] == "none"
        and obj["incomplete_details"]
        == (None if finish == "stop" else {"reason": "max_output_tokens"}),
        "response finish",
    )
    (item,) = obj["output"]
    (part,) = item["content"]
    require(
        item["type"] == "message"
        and item["status"] == status
        and part["type"] == "output_text",
        "unexpected output",
    )
    text = part["text"]
    if stream:
        require(
            all(
                f["response"]["id"] == obj["id"]
                and f["response"]["output"] == []
                for f in frames[:2]
            )
            and frames[2]["item"]["type"] == "message"
            and frames[2]["item"]["id"] == item["id"]
            and all(f["item_id"] == item["id"] for f in frames[3:-2])
            and "".join(f["delta"] for f in frames[4:-4])
            == frames[-4]["text"]
            == text
            and frames[-3]["part"] == part
            and frames[-2]["item"] == item,
            "stream mismatch",
        )
    return text, obj["usage"]["output_tokens"]


def grade(row, case, expected):
    """Count intentional truncation as a fault response only, never a valid answer."""
    route, stream, _, phase = case
    if phase == "schema":
        require(
            row["status"] == 400
            and json.loads(row["wire"])["error"]["code"]
            == "invalid_json_schema",
            "schema not rejected",
        )
        return
    require(row["status"] == 200, "unexpected HTTP status")
    finish = "length" if phase == "limit" else "stop"
    decode = response_result if route == "/v1/responses" else chat_result
    text, tokens = decode(row["wire"], stream, finish)
    require(
        isinstance(text, str) and type(tokens) is int and 0 < tokens <= 160,
        "missing receipt",
    )
    structured.verify(dict(content=text), finish, study.RESULT)
    if phase == "limit":
        require(tokens == 3, "unexpected truncation budget")
    else:
        require(
            fingerprint(json.loads(text)) == fingerprint(expected),
            "wrong typed value",
        )


def recorded_source(path, key, plan):
    """Bind pre-fix runs to byte-exact sources preserved before the HTTP change."""
    archive = ROOT / "docs/performance/experiments/mac16-guarded-exit/sources"
    if path.name in {"20261219T233914Z-d3d90aba", "20261220T000745Z-dcd4d6d6"}:
        if key == "http":
            return archive / "http.py.txt"
        if key == "recovery_grade":
            return archive / "check_guarded_recovery.py.txt"
    return ROOT / plan["inputs"][key]


def audit(path):
    """Bind all 32 inputs and the reader to the immutable record before grading."""
    directory = path.parents[1]
    plan = read_plan(directory)
    status, digest = read_receipt(path, plan, sha(directory / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    reference = load(ROOT / plan["inputs"]["matched_receipt"])
    matched = load(ROOT / plan["inputs"]["matched_cases"])
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-guarded-recovery-v1"
        and plan["command"]
        == [".venv/bin/python", "-u", "scripts/guarded_recovery.py", "{output}"]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and reference["status"] == "complete"
        and reference["case_sha256"] == hashes["matched_cases"]
        and all(hashes[k] == v for k, v in reference["inputs_sha256"].items())
        and all(
            sha(recorded_source(path, k, plan)) == v
            for k, v in hashes.items()
            if not plan["inputs"][k].startswith(".build/")
        )
        and hashes["recovery_driver"] == sha(Path(study.__file__))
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
        "unbound recovery run",
    )
    passed = Counter()
    failures = []
    for i, (row, case) in enumerate(
        zip(data["rows"], study.fixtures(), strict=True)
    ):
        body, expected = study.request(i, *case)
        guard = row["guard"]
        require(
            row["case"] == list(case)
            and row["input_sha256"] == fingerprint(body)
            and row["same_worker"] is True
            and guard["blocked"] is False
            and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30,
            "changed input, worker or guard",
        )
        try:
            grade(row, case, expected)
        except (
            ValueError,
            KeyError,
            IndexError,
            TypeError,
            AttributeError,
        ) as exc:
            failures.append(dict(index=i, case=case, reason=str(exc)[:120]))
        else:
            passed[case[-1]] += 1
    return dict(
        passed=passed,
        failures=failures,
        peak_bytes=max(r["guard"]["peak_bytes"] for r in data["rows"]),
        recovery_pass=not failures
        and passed == dict(schema=8, limit=8, recover=16),
        product_qualified=False,
    )


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
