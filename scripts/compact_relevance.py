"""AX-01/05. Compile exact, length-bounded evidence spans into the selector grammar."""

import copy
import json
import re
import sys
from pathlib import Path
from unittest.mock import patch

import frozen_relevance as prior
import screen_frozen_relevance as screen
from check_agent_32k import require
from perf_journal import load, read_plan, read_receipt, sha

from evoninfer import structured


def spans(text):
    """Offer short contiguous source spans without editing the response."""
    words = list(re.finditer(r"\w+(?:[-']\w+)*", text))
    choices = {"": None}
    for width in (3, 2, 1):
        for first, last in zip(words, words[width - 1 :], strict=False):
            span = text[first.start() : last.end()]
            if 2 <= len(span.encode()) <= 24 and span.isprintable():
                choices[span] = None
                if len(choices) == 128:
                    return list(choices)
    return list(choices)


def request(body):
    """Use the same instructions and 80-token budget with finite evidence fields."""
    result = prior.request(body)
    if result is None:
        return None
    user, fn = prior.text_inputs(body)
    schema = copy.deepcopy(prior.SCHEMA)
    schema["properties"]["requested"]["enum"] = spans(user)
    schema["properties"]["capability"]["enum"] = spans(fn["description"])
    result["response_format"]["json_schema"]["schema"] = schema
    structured.schema(result)
    return result


def assess(body, message, finish):
    """A valid enum documents provenance without proving semantic relevance."""
    decision = prior.assess(body, message, finish)
    structured.verify(message, finish, structured.schema(request(body)))
    return decision


def audit(path):
    """Verify the exact cohort and release no selection score as tool accuracy."""
    study = path.parent.parent
    plan = read_plan(study)
    status, digest = read_receipt(path, plan, sha(study / "plan.json"))
    record = load(path / "receipt.json")
    data = load(path / "cases.json")
    inputs = record["inputs_sha256"]
    guard = data["guard"]
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-compact-relevance-v1"
        and inputs["compact"] == sha(Path(__file__))
        and inputs["screen"] == sha(Path(screen.__file__))
        and inputs["relevance"] == sha(Path(prior.__file__))
        and inputs["libggml-metal.so"] == data["metal_sha256"]
        and inputs["pack"] == screen.guarded.pack.EXPERT[1]
        and inputs["ngram"] == screen.guarded.pack.NGRAM[1]
        and not guard["blocked"]
        and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30
        and data["host"] == record["hardware"],
        "Changed reader or inputs",
    )
    with patch.object(screen, "relevance", sys.modules[__name__]):
        report = screen.grade(data["rows"])
    require(report == data["report"], "Different selector replay")
    return report


if __name__ == "__main__":
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        with patch.object(screen, "relevance", sys.modules[__name__]):
            screen.run(Path(sys.argv[1]))
