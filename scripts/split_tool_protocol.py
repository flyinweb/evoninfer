"""AX-01/05 research protocol. Select the operation and presence of optional fields."""

import datetime
import json
import re

from check_agent_32k import require
from inspect_split_catalogs import selection

from evoninfer import structured


def closed(fields):
    """Require exactly the properties selected for this one generation."""
    return dict(
        type="object",
        properties=fields,
        required=list(fields),
        additionalProperties=False,
    )


def wire(body, instruction, name, schema, budget):
    """Use a closed native grammar when representable, otherwise validate JSON offline."""
    require(0 < budget <= body["max_tokens"], "Invalid stage budget")
    fmt = (
        dict(type="json_object")
        if schema is None
        else dict(
            type="json_schema",
            json_schema=dict(name=name, strict=True, schema=schema),
        )
    )
    *history, question = body["messages"]
    require(question["role"] == "user", "Expected a user request")
    result = dict(
        body,
        stream=False,
        max_tokens=budget,
        response_format=fmt,
        tool_choice="none",
        messages=[
            *history,
            dict(question, content=question["content"] + "\n\n" + instruction),
        ],
    )
    structured.schema(result)
    return result


def selector(body):
    """Expose only operation names and optional key names from the supplied catalog."""
    functions = [t["function"] for t in body["tools"]]
    shape = selection([fn["name"] for fn in functions])
    optional = sorted(
        {
            key
            for fn in functions
            for key in fn["parameters"]["properties"]
            if key not in fn["parameters"].get("required", [])
        }
    )
    instruction = (
        "Plan one operation only. Choose the most specific function that directly fulfills "
        "the request. Select none if no function fits or essential information is missing."
    )
    if optional:
        shape = closed(
            dict(
                **shape["properties"],
                include=dict(
                    type="array", items=dict(type="string", enum=optional)
                ),
            )
        )
        instruction += (
            " In include, list only optional parameter names of that function explicitly "
            "requested or implied by the user. Do not include required fields or defaults. "
            "Return an empty list when none apply."
        )
    return wire(body, instruction, "selection", shape, body["max_tokens"])


def native(node):
    """Map supported types. Nested maps with variable keys require a separate check."""
    kind = node["type"]
    require(kind in structured.TYPES, "Unknown type")
    allowed = {
        "type",
        "description",
        "optional",
        "default",
        "enum",
        "format",
        "maximum",
    }
    if kind == "object":
        allowed.update(("properties", "required", "additionalProperties"))
    if kind == "array":
        allowed.add("items")
    require(not node.keys() - allowed, "Unsupported argument constraint")
    if "format" in node:
        require(kind == "string" and node["format"] == "date", "Unknown format")
    if "maximum" in node:
        require(kind in ("number", "integer"), "Invalid maximum")
    if "enum" in node:
        require(kind == "string", "Unsupported enum")
    if kind == "object":
        props = node.get("properties")
        require(
            node.get("additionalProperties", False) is False,
            "Open declared fields",
        )
        if props is None:
            return None
        keys = node.get("required", [])
        require(
            set(keys) <= props.keys() and len(set(keys)) == len(keys),
            "Invalid required fields",
        )
        fields = {key: native(spec) for key, spec in props.items()}
        if set(keys) != props.keys() or None in fields.values():
            return None
        return closed(fields)
    if kind == "array":
        child = native(node["items"])
        return dict(type="array", items=child) if child is not None else None
    return {
        key: value for key, value in node.items() if key in ("type", "enum")
    }


def arguments(body, decision, budget):
    """Compile exactly one shape. Never fill defaults or drop a proposed key."""
    name = decision["operation"]
    include = decision.get("include", [])
    require(len(set(include)) == len(include), "Duplicate optional field")
    if name == "none":
        require(not include, "Abstention with fields")
        return None
    (fn,) = [
        t["function"] for t in body["tools"] if t["function"]["name"] == name
    ]
    root = fn["parameters"]
    native(root)
    props = root["properties"]
    required = set(root.get("required", []))
    require(set(include) <= props.keys() - required, "Invalid optional field")
    keys = required.union(include)
    fields = {k: native(v) for k, v in props.items() if k in keys}
    shape = None if None in fields.values() else closed(fields)
    instruction = (
        f"Selected operation: {name}. Return just the JSON arguments using exactly "
        f"these fields: {json.dumps(list(fields))}. Use only values grounded in "
        "the request. Follow each field's declared type, units and allowed values."
    )
    return wire(body, instruction, "arguments", shape, budget)


def validate(value, spec):
    """Check values recursively without casting, normalizing or inserting keys."""
    kind = spec["type"]
    require(type(value) in structured.TYPES[kind], "Wrong argument type")
    if "enum" in spec:
        require(value in spec["enum"], "Invalid enum")
    if "maximum" in spec:
        require(value <= spec["maximum"], "Out of range")
    if "format" in spec:
        require(
            re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is not None,
            "Expected a date",
        )
        datetime.date.fromisoformat(value)
    if kind == "array":
        for element in value:
            validate(element, spec["items"])
    if kind == "object" and "properties" in spec:
        props = spec["properties"]
        require(
            set(spec.get("required", [])) <= value.keys() <= props.keys(),
            "Wrong keys",
        )
        for key, item in value.items():
            validate(item, props[key])


def proposal(body, decision, text):
    """Construct a local proposal from unmodified argument bytes. Never execute it."""
    name = decision["operation"]
    (root,) = [
        t["function"]["parameters"]
        for t in body["tools"]
        if t["function"]["name"] == name
    ]
    structured.verify(dict(content=text), "stop", None)
    values = json.loads(text)
    require(
        values.keys()
        == set(root.get("required", [])).union(decision.get("include", [])),
        "Changed field presence",
    )
    validate(values, root)
    return dict(
        type="function", id="local", function=dict(name=name, arguments=text)
    )
