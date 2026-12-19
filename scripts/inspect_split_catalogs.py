"""Check AX-01/05 selector compatibility on pinned catalogs without reading answers."""

import json
from collections import Counter

import measure_mac_tools as tools
from check_agent_32k import require
from perf_journal import sha

from evoninfer import structured


def selection(names):
    """Validate an exact operation vocabulary with a distinct abstention token."""
    require("none" not in names and names, "Ambiguous abstention")
    schema = dict(
        type="object",
        additionalProperties=False,
        required=["operation"],
        properties=dict(operation=dict(type="string", enum=[*names, "none"])),
    )
    return structured.schema(
        dict(
            response_format=dict(
                type="json_schema",
                json_schema=dict(name="selection", strict=True, schema=schema),
            )
        )
    )


def inspect():
    """Count input constraints separately from generated action correctness."""
    source = tools.ROOT / tools.FILE
    digest = sha(source)
    require(digest == tools.SOURCES[tools.FILE], "Wrong BFCL snapshot")
    rows = tools.read_rows(source)
    require(
        len(rows) == len({row["id"] for row in rows}) == 200, "Wrong case set"
    )
    sizes = Counter()
    optional = nested = defaults = 0
    for row in rows:
        functions = row["function"]
        selection([fn["name"].replace(".", "_") for fn in functions])
        sizes[str(len(functions))] += 1
        roots = [fn["parameters"] for fn in functions]
        properties = [
            spec for root in roots for spec in root["properties"].values()
        ]
        optional += any(
            set(root["properties"]) - set(root.get("required", []))
            for root in roots
        )
        defaults += any("default" in prop for prop in properties)
        nested += any(
            prop.get("type") in ("array", "tuple", "dict", "object")
            for prop in properties
        )
    return dict(
        source_sha256=digest,
        cases=len(rows),
        catalog_sizes=dict(sorted(sizes.items())),
        selection_schemas_validated=sum(sizes.values()),
        with_optional_arguments=optional,
        with_default_arguments=defaults,
        with_container_arguments=nested,
    )


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
