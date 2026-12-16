"""Freeze a website-only snapshot from the same policy that drives Model setup."""

import argparse
import hashlib
import json
from pathlib import Path

from evoninfer import config, mac_profiles

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/performance/mac-hardware-matrix.md"
EXPERIMENTS = ROOT / "docs/performance/experiments"
START = "<!-- mac-matrix:begin -->"
END = "<!-- mac-matrix:end -->"
ATTEMPTS = {
    "quality": "20261216T103935Z-41a8164c",
    "tools": "20261216T104512Z-653edc35",
}


def sha(content):
    """Hash the original bytes for comparison with journal receipts."""
    return hashlib.sha256(content).hexdigest()


def snapshot():
    """Require complete reviewed attempts and copy case bytes without rewriting them."""
    cases = {}
    index = dict(
        model=mac_profiles.catalog()["model"],
        rows=list(mac_profiles.profiles()),
        studies={},
        profiles={},
    )
    weights = json.loads((config.DATA / "qwen4-precisions.json").read_text())
    packages = {v["name"]: v for v in weights["variants"]}
    for item in mac_profiles.catalog()["profiles"]:
        package = packages[item["variant"]]
        size = package["weight_bytes"] + (
            weights["draft_weight_bytes"] if item["draft"] else 0
        )
        index["profiles"][item["id"]] = dict(
            item,
            weight_bytes=size,
            revision=package["revision"],
            repository=package["repository"],
        )
    for key, attempt in ATTEMPTS.items():
        base = EXPERIMENTS / ("mac-matrix-" + key)
        folder = base / "attempts" / attempt
        review = json.loads((base / "review.json").read_bytes())
        raw = (folder / "receipt.json").read_bytes()
        record = json.loads(raw)
        path = folder / "cases.json"
        data = path.read_bytes()
        if (
            review["decision"] != "retain-observation"
            or review["attempts"][attempt] != sha(raw)
            or record["status"] != "complete"
            or record["exit_code"] != 0
            or record["case_sha256"] != sha(data)
            or record["plan_sha256"] != sha((base / "plan.json").read_bytes())
            or review["evidence"][str(path.relative_to(ROOT))] != sha(data)
        ):
            raise ValueError(f"Unreviewed matrix study: {key}")
        cases[key + ".json"] = data
        index["studies"][key] = dict(
            attempt=attempt,
            source=record["commit"],
            date=record["ended_at"][:10],
            case_sha256=sha(data),
            receipt_sha256=sha(raw),
            patch_sha256=record.get("patch_sha256"),
        )
    cases["profiles.json"] = (
        json.dumps(index, indent=2, ensure_ascii=False) + "\n"
    ).encode()
    return cases


def table(index):
    """Render one row for each documented hardware combination."""
    lines = [
        "| Apple chip | Unified GB | Limit GiB | Weights | SSD GiB | Context | GPU family | Execution path | CPU path for GGUF |",
        "|---|---:|---:|---|---:|---:|---:|---|---|",
    ]
    for row in index["rows"]:
        item = index["profiles"][row["profile"]]
        cpu = row["cpu"] if row["profile"].startswith("iq") else "—"
        lines.append(
            f"| [{row['chip']}]({row['reference']}) | {row['ram']} | {row['budget']:g} | "
            f"{item['variant']} | {item['weight_bytes'] / 2**30:.2f} | {row['context']:,} | "
            f"{row['family']} | {row['engine']} | {cpu} |"
        )
    return "\n".join(lines)


def tool_summary(records):
    """Bundle only aggregate paired scores, never user prompts, for offline setup."""
    import site_mac_matrix

    tools = json.loads(records["tools.json"])
    quality = json.loads(records["quality.json"])
    reference = site_mac_matrix._passed(tools["profiles"]["q4"])
    scores = []
    for name, arm in tools["profiles"].items():
        metrics = site_mac_matrix._metrics(
            quality["profiles"][name], arm, reference
        )
        scores.append(
            dict(
                variant=arm["variant"],
                draft=arm["draft"],
                passed=metrics["passed"],
                count=len(arm["cases"]),
                q4=len(reference),
                delta=metrics["delta"],
                regressions=len(metrics["lost"]),
                recoveries=len(metrics["gained"]),
            )
        )
    return (
        json.dumps(
            dict(
                host=tools["host"],
                sha256=sha(records["tools.json"]),
                profiles=scores,
            ),
            indent=2,
        )
        + "\n"
    ).encode()


def export(site, write=False):
    """Check or write both surfaces without changing the shipped client tree."""
    records = snapshot()
    path = site / "public/benchmarks/mac-matrix"
    before, section = DOC.read_text().split(START)
    _, after = section.split(END)
    body = (
        before
        + START
        + "\n\n"
        + table(json.loads(records["profiles.json"]))
        + "\n\n"
        + END
        + after
    )
    files = {path / key: value for key, value in records.items()}
    files[DOC] = body.encode()
    files[config.DATA / "mac-tool-grades.json"] = tool_summary(records)
    for output, data in files.items():
        if write:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(data)
        elif not output.is_file() or output.read_bytes() != data:
            raise ValueError(
                f"Stale Mac matrix: {output}. Run scripts/export_mac_matrix.py --write."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=ROOT / "website")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    export(args.site, args.write)
