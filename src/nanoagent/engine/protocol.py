"""Normalize optional schema properties and boolean XML tool values."""

from nanoagent.vendor import qwen4_tool_protocol as protocol


def canonical_schema(schema):
    """BFCL uses a property-level optional annotation. Requiredness lives on its parent."""
    if not isinstance(schema, dict):
        return schema
    out = dict(schema)
    if isinstance(out.get("optional"), bool):
        del out["optional"]
    for k in ("properties", "$defs", "definitions"):
        if isinstance(out.get(k), dict):
            out[k] = {
                name: canonical_schema(val) for name, val in out[k].items()
            }
    for k in ("items", "additionalProperties", "not"):
        if k in out:
            out[k] = canonical_schema(out[k])
    for k in ("allOf", "anyOf", "oneOf"):
        if isinstance(out.get(k), list):
            out[k] = [canonical_schema(v) for v in out[k]]
    return out


def configure_tool_parser(*, normalize_schema=True):
    """Apply the typed XML tool decoder to the adapter."""
    parse = protocol.parse_completion
    coerce = protocol._coerce

    def typed_value(raw, schema):
        if (
            isinstance(schema, dict)
            and schema.get("type") == "boolean"
            and raw.strip().lower() in ("true", "false")
        ):
            raw = raw.strip().lower()
        return coerce(raw, schema)

    def parse_validated(text, tools, **options):
        checked = []
        for tool in tools or []:
            fn = tool["function"]
            checked.append(
                dict(
                    tool,
                    function=dict(
                        fn,
                        parameters=canonical_schema(fn.get("parameters", {})),
                    ),
                )
            )
        return parse(text, checked, **options)

    protocol._coerce = typed_value
    if normalize_schema:
        protocol.parse_completion = parse_validated
