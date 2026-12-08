"""Versioned offline dataset catalog and declarative import validation."""

import hashlib
import json
import re

from nanoagent.config import DATA

SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,63}\Z")
CATEGORIES = {"math", "agent", "code", "long", "custom"}
BUILTIN = {"gsm8k", "agent-tools", "aider-python", "long-iteration"}


def _string(value, limit):
    return (
        isinstance(value, str) and bool(value.strip()) and len(value) <= limit
    )


def validate(data):
    """Validate an uploaded dataset without interpreting code, URLs or tools."""
    if (
        not isinstance(data, dict)
        or type(data.get("version")) is not int
        or data["version"] != 1
    ):
        raise ValueError("Expected dataset schema version 1")
    if set(data) - {
        "version",
        "id",
        "name",
        "description",
        "category",
        "source",
        "cases",
    }:
        raise ValueError("Unknown dataset field")
    if (
        not isinstance(data.get("id"), str)
        or not SLUG.fullmatch(data["id"])
        or data["id"] in BUILTIN
    ):
        raise ValueError(
            "Choose a new lowercase dataset ID (letters, digits and hyphens)"
        )
    if (
        not _string(data.get("name"), 80)
        or data.get("category", "custom") not in CATEGORIES
    ):
        raise ValueError("Invalid name or category")
    rows = data.get("cases")
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
        raise ValueError("A dataset must contain 1–100 cases")
    ids = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {
            "id",
            "kind",
            "prompt",
            "expected",
        }:
            raise ValueError("Each case needs id, kind, prompt and expected")
        key = row["id"]
        if not isinstance(key, str) or not SLUG.fullmatch(key) or key in ids:
            raise ValueError("Case IDs must be valid and unique")
        ids.add(key)
        if (
            row["kind"] not in ("exact", "number")
            or not _string(row["prompt"], 8192)
            or not _string(row["expected"], 512)
        ):
            raise ValueError("Custom cases accept exact text or a number")
        if row["kind"] == "number" and not re.fullmatch(
            r"-?\d+(?:\.\d+)?", row["expected"]
        ):
            raise ValueError("Numeric expected answers must be decimal strings")
    for key in ("description", "source"):
        if (
            not isinstance(data.get(key, ""), str)
            or len(data.get(key, "")) > 512
        ):
            raise ValueError("Description or source is too long")
    return {
        "category": "custom",
        "description": "",
        "source": "Local import",
        **data,
    }


def get(store, key):
    """Load a built-in by its fixed identifier or look up a user dataset."""
    if key in BUILTIN:
        return json.loads((DATA / "datasets" / (key + ".json")).read_text())
    return store.get("datasets", key)


def catalog(store):
    """List compact cards without copying all prompts into the dashboard."""
    data = [get(store, key) for key in sorted(BUILTIN)] + store.rows("datasets")
    return [
        {
            **{k: v for k, v in item.items() if k != "cases"},
            "count": len(item["cases"]),
            "builtin": item["id"] in BUILTIN,
        }
        for item in data
    ]


def checksum(data):
    """Identify the immutable snapshot used to grade a run."""
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
