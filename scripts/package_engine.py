"""Package the native macOS arm64 engine with its locked Python launcher."""

import argparse
import gzip
import hashlib
import io
import json
import os
import platform
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "evoninfer-engine-0.1.0-macos-arm64"
LAUNCHER = """#!/bin/sh
set -eu
launcher=$0
while [ -L "$launcher" ]; do
    destination=$(readlink "$launcher")
    case $destination in
        /*) launcher=$destination ;;
        *) launcher=$(dirname -- "$launcher")/$destination ;;
    esac
done
root=$(CDPATH= cd -- "$(dirname -- "$launcher")" && pwd -P)
export EVONINFER_BUILD="$root/libexec"
if [ -x "$root/python/bin/python3.12" ]; then
    exec "$root/python/bin/python3.12" -I -B -m evoninfer "$@"
fi
if ! command -v uv >/dev/null 2>&1; then
    echo 'Install uv from https://docs.astral.sh/uv/ and run this command again.' >&2
    exit 2
fi
export PYTHONPYCACHEPREFIX="$root/.bytecode/@SOURCE_FINGERPRINT@"
exec uv run --locked --no-dev --extra inference --project "$root" evoninfer "$@"
"""


def engine_launcher(files):
    """Isolate bytecode caches across reproducible, same-timestamp package updates."""
    signature = hashlib.sha256()
    for name, data in sorted(files.items()):
        if name.endswith(".py") or name in ("uv.lock", "pyproject.toml"):
            signature.update(
                name.encode() + b"\0" + hashlib.sha256(data).digest()
            )
    return LAUNCHER.replace(
        "@SOURCE_FINGERPRINT@", signature.hexdigest()
    ).encode()


def package(output):
    """Include only explicit runtime resources, binaries and redistribution notices."""
    build = Path(
        os.environ.get(
            "EVONINFER_BUILD",
            os.environ.get("NANOAGENT_BUILD", ROOT / ".build"),
        )
    )
    files = {
        name: (ROOT / name).read_bytes()
        for name in (
            "pyproject.toml",
            "uv.lock",
            "LICENSE",
            "NOTICE",
            "THIRD_PARTY_NOTICES.md",
        )
    }
    files["README.md"] = (ROOT / "docs/engine-quickstart.md").read_bytes()
    files["libexec/native/bin/nano"] = (build / "native/bin/nano").read_bytes()
    files["libexec/fusion/release/libnano_inferd_core.dylib"] = (
        build / "fusion/release/libnano_inferd_core.dylib"
    ).read_bytes()
    for directory in (
        "src/evoninfer",
        "src/nanoagent",
        "LICENSES",
        "native/nanoattention/licenses",
    ):
        for p in (ROOT / directory).rglob("*"):
            if (
                p.is_file()
                and "__pycache__" not in p.parts
                and p.suffix != ".pyc"
                and not p.name.startswith(".")
            ):
                files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    files["evoninfer"] = files["nanoagent"] = engine_launcher(files)
    for name in ("LICENSE", "PROVENANCE.md", "THIRD_PARTY_NOTICES.md"):
        path = "native/nanoattention/" + name
        files[path] = (ROOT / path).read_bytes()
    graph = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--manifest-path",
                str(ROOT / "native/fusion/Cargo.toml"),
                "--format-version",
                "1",
                "--locked",
            ]
        )
    )
    components = []
    for item in graph["packages"]:
        if not item["source"]:
            continue
        folder = Path(item["manifest_path"]).parent
        names = []
        for p in folder.iterdir():
            if p.is_file() and p.name.upper().startswith(
                ("LICENSE", "COPYING", "NOTICE")
            ):
                name = (
                    f"licenses/rust/{item['name']}-{item['version']}/{p.name}"
                )
                files[name] = p.read_bytes()
                names.append(name)
        components.append(
            dict(
                name=item["name"],
                version=item["version"],
                license=item["license"],
                notices=sorted(names),
            )
        )
    files["licenses/rust/index.json"] = json.dumps(
        components, indent=2
    ).encode()
    files["START-HERE.txt"] = b"""EvonInfer local engine for Apple silicon

1. Install uv and keep this extracted folder in a writable location.
2. Run ./evoninfer models fetch to download the pinned target and draft.
   Existing weights can be selected with NANO_TARGET_DIR and NANO_DRAFT_DIR.
3. Run ./evoninfer serve. The default base is http://127.0.0.1:18767/v1.
4. Open EvonWork. Connection can use the local server's key.
   Run ./evoninfer key to display it privately. Keep the terminal and key private.
5. Run ./evoninfer console to open the web client, or ./evoninfer selftest to check fixtures.

The first launch installs locked Python dependencies and needs internet access or a populated uv cache.
The archive supplies native inference and scheduling binaries. A local build uses an ad-hoc signature.
"""
    checks = "".join(
        hashlib.sha256(data).hexdigest() + "  " + name + "\n"
        for name, data in sorted(files.items())
    )
    files["SHA256SUMS"] = checks.encode()
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".partial")
    with (
        tmp.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped,
        tarfile.open(fileobj=zipped, mode="w") as archive,
    ):
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(NAME + "/" + name)
            info.size = len(data)
            info.mode = (
                0o755
                if name in ("evoninfer", "nanoagent", "libexec/native/bin/nano")
                else 0o644
            )
            archive.addfile(info, io.BytesIO(data))
    tmp.replace(output)
    output.with_suffix(".gz.sha256").write_text(
        hashlib.sha256(output.read_bytes()).hexdigest()
        + "  "
        + output.name
        + "\n"
    )
    print(f"Built {output.name} with {len(files)} files.")


def main():
    """Build the archive for the supported Apple silicon host."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out", type=Path, default=ROOT / "dist" / (NAME + ".tar.gz")
    )
    args = p.parse_args()
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        p.error("Build on the validated macOS arm64 target")
    package(args.out)


if __name__ == "__main__":
    main()
