"""AX-01/05. Test the tool-disabled relevance decision before argument generation."""

import json
import sys
from pathlib import Path

import frozen_relevance as relevance
import measure_guarded_mma as guarded
import screen_single_tool as single
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import load, read_plan, read_receipt, save, sha
from screen_split_catalogs import ask

from evoninfer import config, hardware, memory
from evoninfer.http import RequestError


def fixtures():
    """Alternate independent, single-function requests without exposing labels."""
    files = []
    for name, digest in single.SOURCES.items():
        source = single.bfcl.ROOT / name
        require(sha(source) == digest, "Changed source")
        files.append(single.bfcl.read_rows(source))
    questions, answers, negatives = files
    for i in range(30):
        pos, neg = 2 + 13 * i, 2 + 8 * i
        require(
            questions[pos]["id"] == answers[pos]["id"] == f"simple_python_{pos}"
            and negatives[neg]["id"] == f"irrelevance_{neg}",
            "Changed IDs",
        )
        pair = [(questions[pos], True), (negatives[neg], False)]
        for item, expected in pair[:: 1 if i % 2 == 0 else -1]:
            (fn,) = item["function"]
            tool = dict(
                fn,
                name=fn["name"].replace(".", "_"),
                parameters=single.bfcl.schema(
                    fn["parameters"], single.bfcl.TYPES
                ),
            )
            body = dict(
                model=config.MODEL,
                messages=item["question"][0],
                tools=single.bfcl.tools_for([tool]),
                max_tokens=160,
                user="demo",
            )
            yield item["id"], expected, body


def grade(rows):
    """Count raw false permits even when evidence validation stopped them."""
    report = dict(
        positive=0,
        negative=0,
        wrong_permit=[],
        intercepted=[],
        false_refusal=[],
        incomplete=[],
        truncated=[],
    )
    for row, (key, expected, body) in zip(rows, fixtures(), strict=True):
        request = relevance.request(body)
        require(
            row["id"] == key
            and row["input_sha256"] == fingerprint(request)
            and row["budget"] == request["max_tokens"],
            "Unmatched case",
        )
        if row.get("finish") == "length":
            report["truncated"].append(key)
        try:
            decision = relevance.assess(body, row["message"], row["finish"])
        except (ValueError, KeyError, RequestError):
            report["incomplete"].append(key)
            continue
        if expected:
            if decision["permit"]:
                report["positive"] += 1
            else:
                report["false_refusal"].append(key)
        elif decision["raw"] == "supported":
            report["wrong_permit"].append(key)
            if not decision["permit"]:
                report["intercepted"].append(key)
        else:
            report["negative"] += 1
    report["advance"] = (
        report["positive"] >= 28
        and report["negative"] == 30
        and not report["incomplete"]
    )
    return report


def run(path):
    """The service never receives a callable function for this selection-only study."""
    require(
        not path.exists() and memory.pressure() == 1,
        "Busy host or reused output",
    )
    data = dict(host=hardware.identity(), simulated_ram=True, rows=[])
    require(
        data["host"]["ram_bytes"] == 96 << 30
        and data["host"]["chip"] == "Apple M2 Max",
        "Wrong host",
    )
    guarded.pack.verify(guarded.EXPERT, guarded.pack.EXPERT)
    guarded.pack.verify(guarded.NGRAM, guarded.pack.NGRAM)
    save(path, data)
    with single.screen_mac16.server(
        __file__, 16, False, data, expected_draft=False
    ) as client:
        for key, _, body in fixtures():
            row = dict(id=key)
            data["rows"].append(row)
            ask(client, relevance.request(body), row)
            guard = (
                client.get("/nano/diagnostics")
                .raise_for_status()
                .json()["memory_guard"]
            )
            data["guard"] = guard
            save(path, data)
            require(
                not guard["blocked"]
                and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30
                and memory.pressure() == 1,
                "Memory guard",
            )
            require(
                len(data["rows"]) < 3
                or not all("error" in r for r in data["rows"][-3:]),
                "Transport failures",
            )
        data["metal_sha256"] = guarded.warm.verify(guarded.FOLDER, 2048)
        data["report"] = grade(data["rows"])
        save(path, data)
        print(data["report"], flush=True)


def audit(path):
    """Recompute only selector coverage. Never award first-call credit."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    data = load(path / "cases.json")
    inputs = receipt["inputs_sha256"]
    guard = data["guard"]
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-frozen-relevance-v1"
        and inputs["relevance"] == sha(Path(relevance.__file__))
        and inputs["screen"] == sha(Path(__file__))
        and inputs["libggml-metal.so"] == data["metal_sha256"]
        and inputs["pack"] == guarded.pack.EXPERT[1]
        and inputs["ngram"] == guarded.pack.NGRAM[1]
        and not guard["blocked"]
        and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30
        and data["host"] == receipt["hardware"],
        "Changed selector or incomplete run",
    )
    report = grade(data["rows"])
    require(data["report"] == report, "Regraded result changed")
    return report


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        import os

        os.environ["SCREEN_MAC16"] = "iq1-compact"
        raise SystemExit(guarded.worker())
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
