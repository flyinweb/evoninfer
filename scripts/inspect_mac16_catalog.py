"""Replay the private Code templates without generating or executing an action."""

import hashlib
import json
import sys
from pathlib import Path

from agent_32k_cases import fingerprint
from check_mac16_catalog import ROOT, STUDY, audit, load, require, sha, study

from evoninfer import memory
from evoninfer import paged_model as pm
from evoninfer.engine import gguf


def inspect(path):
    """Check which operations are present after native template expansion."""
    audit(path)
    plan = load(STUDY / "plan.json")
    hashes = load(path / "receipt.json")["inputs_sha256"]
    require(memory.pressure() == 1, "Wait for normal memory pressure")
    for key, item in plan["inputs"].items():
        if key in ("base1", "base2") or item.startswith(
            ".build/checkpoint-trace/"
        ):
            require(sha(ROOT / item) == hashes[key], "Changed input " + key)
    reader = pm.Reader(
        pm.VARIANT,
        True,
        64,
        512,
        physical_bytes=16 << 30,
        prefill=pm.BRANCH_MODE,
    )
    engine = gguf.GgufBackend(
        ROOT / plan["inputs"]["control-llama-server"],
        (ROOT / plan["inputs"]["base1"]).resolve(),
        dict(context=32768, max_tokens=4096, slots=1, effort="off"),
        12 << 30,
        reader,
    )
    engine.guard = memory.MemoryGuard(engine, engine.limit)
    rows = []
    try:
        with study.fixtures():
            for case in load(path / "cases.json")["arms"][0]["cases"]:
                if case["kind"] != "code":
                    continue
                require(memory.pressure() == 1, "Memory pressure changed")
                body, _ = study.fixture("code", case["phase"])
                request, _, _ = engine.prepare(body)
                worker = engine.worker()
                prompt = worker.json("/apply-template", request)["prompt"]
                tokens = gguf.prompt_length(worker, request)
                call = case["calls"][0]
                require(
                    tokens == call["prompt"]
                    and fingerprint(body) == call["input_sha256"],
                    "Rendered length or original request changed",
                )
                operations = {}
                for item in body["tools"]:
                    fn = item["function"]
                    operations[fn["name"]] = prompt.find(fn["description"])
                require(
                    0 <= operations["read_ci_run"] < operations["replace_line"]
                    and body["messages"][-1]["content"] in prompt,
                    "Catalog or user message lost",
                )
                engine.guard.check()
                rows.append(
                    dict(
                        phase=case["phase"],
                        tokens=tokens,
                        description_offsets=operations,
                        prompt_sha256=hashlib.sha256(
                            prompt.encode()
                        ).hexdigest(),
                        request_sha256=fingerprint(body),
                    )
                )
    finally:
        engine.guard.close()
        engine.close()
    return dict(receipt_sha256=sha(path / "receipt.json"), code=rows)


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2))
