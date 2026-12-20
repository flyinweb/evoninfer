"""Gather the license notices shipped inside the macOS client."""

import hashlib
import importlib.metadata as metadata
import json
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "desktop/src-tauri/resources/licenses"


def assemble(target):
    """Keep one copy of each license text with a per-component index."""
    target.mkdir(parents=True, exist_ok=True)
    texts = target / "texts"
    texts.mkdir(exist_ok=True)
    components = []

    def add(name, version, expression, files):
        notices = {}
        for path in sorted(set(files)):
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            item = texts / (digest + ".txt")
            if not item.exists():
                item.write_bytes(data)
            notices[path.name] = "texts/" + item.name
        if not notices and not expression:
            raise ValueError("Missing license declaration for " + name)
        components.append(
            dict(
                name=name, version=version, license=expression, notices=notices
            )
        )

    add(
        "evoninfer",
        "0.9.0",
        "Apache-2.0",
        [
            ROOT / "LICENSE",
            ROOT / "NOTICE",
            ROOT / "THIRD_PARTY_NOTICES.md",
            *(ROOT / "LICENSES").glob("*.txt"),
        ],
    )
    add(
        "llama.cpp and ggml",
        "b13104",
        "MIT",
        [ROOT / ".build/desktop/local-engine/libexec/llama/LICENSE"],
    )
    add(
        "Splash sparse row store and SSD readers",
        "dc47951c3e2b778f3acae00dfd598eaa1be59c1b",
        "Apache-2.0",
        [ROOT / ".build/desktop/local-engine/libexec/llama/LICENSE-Splash"],
    )
    add(
        "CPython",
        sys.version.split()[0],
        "Python-2.0",
        [Path(sysconfig.get_path("stdlib")) / "LICENSE.txt"],
    )
    # Include every locked distribution shipped inside the local Bot gateway.
    for name in (
        "pyinstaller",
        "pyinstaller-hooks-contrib",
        "aiohttp",
        "aiohappyeyeballs",
        "aiosignal",
        "attrs",
        "frozenlist",
        "multidict",
        "propcache",
        "yarl",
        "idna",
        "deepseek-harness-runtime-bin",
    ):
        package = metadata.distribution(name)
        files = [
            Path(package.locate_file(f))
            for f in package.files or []
            if ".dist-info/" in str(f)
            and (
                "licenses/" in str(f)
                or f.name.upper().startswith(("LICENSE", "COPYING", "NOTICE"))
            )
        ]
        add(
            name,
            package.version,
            package.metadata.get("License-Expression"),
            files,
        )
    manifest = ROOT / "desktop/src-tauri/Cargo.toml"
    graph = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--locked",
                "--filter-platform",
                "aarch64-apple-darwin",
                "--format-version",
                "1",
                "--manifest-path",
                str(manifest),
            ]
        )
    )
    resolved = {node["id"] for node in graph["resolve"]["nodes"]}
    for item in graph["packages"]:
        if item["id"] not in resolved or not item["source"]:
            continue
        folder = Path(item["manifest_path"]).parent
        files = [
            p
            for parent in (folder, folder / "licenses", folder / "LICENSES")
            if parent.is_dir()
            for p in parent.iterdir()
            if p.is_file()
            and (
                parent != folder
                or p.name.upper().startswith(
                    ("LICENSE", "COPYING", "NOTICE", "UNLICENSE", "LICENCE")
                )
            )
        ]
        if item["license_file"]:
            files.append(folder / item["license_file"])
        add(item["name"], item["version"], item["license"], files)
    index = json.dumps(
        sorted(components, key=lambda r: (r["name"].lower(), r["version"])),
        indent=2,
    )
    (target / "index.json").write_text(index + "\n")
    print(
        f"Collected {len(components)} component records and {len(list(texts.iterdir()))} distinct texts."
    )


def main():
    """Replace generated resources after successfully resolving the locked graph."""
    import shutil

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TARGET.parent) as tmp:
        stage = Path(tmp) / "licenses"
        assemble(stage)
        if TARGET.exists():
            shutil.rmtree(TARGET)
        os.replace(stage, TARGET)


if __name__ == "__main__":
    main()
