"""AX-01/05 offline candidate for mutually exclusive tool and field choices."""

import json
import re
from collections import Counter
from itertools import combinations

import screen_split_catalogs as study
from check_agent_32k import require
from inspect_split_catalogs import selection

from evoninfer import structured


def compile_choices(body):
    """Encode one legal top-level field set per enum value, plus abstention."""
    table = {"none": ("none", ())}
    for tool in body["tools"]:
        fn = tool["function"]
        name = fn["name"]
        root = fn["parameters"]
        fields = root["properties"]
        required = root.get("required", [])
        require(
            name not in table
            and all(
                isinstance(key, str) and re.fullmatch(r"[\w-]+", key)
                for key in (name, *fields)
            )
            and len(set(required)) == len(required)
            and set(required) <= fields.keys(),
            "Ambiguous name or field declaration",
        )
        optional = sorted(fields.keys() - set(required))
        require(
            len(optional) < 7 and len(table) + (1 << len(optional)) <= 128,
            "Choice vocabulary exceeds the strict enum limit",
        )
        for size in range(len(optional) + 1):
            for include in combinations(optional, size):
                label = name + ("?" + ",".join(include) if include else "")
                table[label] = (name, include)
    schema = selection(list(table)[1:])
    return schema, table


def decode(body, text, finish):
    """Only accept a complete choice verbatim. Do not infer a missing field."""
    schema, table = compile_choices(body)
    require(finish == "stop", "Incomplete selection")
    structured.verify(dict(content=text), finish, schema)
    name, include = table[json.loads(text)["operation"]]
    return dict(operation=name, include=list(include))


def inventory(rows):
    """Exercise all legal choices without reference answers or a model."""
    sizes = Counter()
    modes = Counter()
    for body in rows:
        schema, table = compile_choices(body)
        sizes[len(table)] += 1
        for label in schema["properties"]["operation"]["enum"]:
            text = json.dumps(dict(operation=label))
            decision = decode(body, text, "stop")
            request = study.protocol.arguments(
                body, decision, body["max_tokens"]
            )
            if request is not None:
                modes[request["response_format"]["type"]] += 1
    return dict(
        cases=sum(sizes.values()),
        max_choices=max(sizes),
        argument_modes=dict(modes),
    )


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                positive=inventory(b for _, b, _ in study.gate.cohort()),
                negative=inventory(b for _, b in study.negatives()),
            ),
            indent=2,
        )
    )
