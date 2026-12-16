"""Refresh the offline file inventory for the pinned Qwen4 setup choices."""

import fnmatch
import json
import re
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "src/evoninfer/data"


def main():
    """Record immutable Hub blobs without downloading model weights."""
    from evoninfer import config

    catalog = json.loads((DATA / "qwen4-precisions.json").read_text())
    choices = [
        dict(
            name="GGUF DFlash2",
            repository="gufo-org/Qwen4-35B-A3B-DFlash2-GGUF",
            revision="66d7eb473e4a26ce6331e7cf78a2551b439e341a",
            files="Qwen4-35B-A3B-DFlash2-BF16.gguf",
            weight_bytes=801484032,
        ),
        *catalog["variants"],
        dict(
            name="DFlash2",
            repository=config.MODEL_FILES["draft"][0],
            revision=config.MODEL_FILES["draft"][1],
            files="*.safetensors",
            weight_bytes=catalog["draft_weight_bytes"],
        ),
    ]
    trees, lock = {}, {}
    for choice in choices:
        repo, rev = choice["repository"], choice["revision"]
        if (repo, rev) not in trees:
            url = f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true&limit=1000"
            rows = []
            while url:
                with urllib.request.urlopen(url, timeout=60) as response:
                    rows.extend(json.load(response))
                    next_page = re.search(
                        r'<([^>]+)>;\s*rel="next"',
                        response.headers.get("Link", ""),
                    )
                    url = next_page[1] if next_page else None
            trees[repo, rev] = rows
        files, weight_bytes = [], 0
        for row in trees[repo, rev]:
            name = row["path"]
            if row["type"] != "file":
                continue
            if fnmatch.fnmatchcase(name, choice["files"]):
                weight_bytes += row["size"]
            elif (
                choice["files"].endswith(".gguf")
                or "/" in name
                or not name.endswith((".json", ".txt", ".jinja", ".model"))
            ):
                continue
            lfs = row.get("lfs")
            files.append(
                dict(
                    path=name,
                    size=row["size"],
                    digest=("sha256:" + lfs["oid"])
                    if lfs
                    else ("git-sha1:" + row["oid"]),
                )
            )
        if weight_bytes != choice["weight_bytes"]:
            raise ValueError(
                "Incomplete weight inventory for " + choice["name"]
            )
        lock[choice["name"]] = dict(
            repository=repo,
            revision=rev,
            files=sorted(files, key=lambda f: f["path"]),
        )
    (DATA / "setup-files.json").write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    main()
