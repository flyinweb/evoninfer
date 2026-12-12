"""Archive the frozen research worker, build sources and reviewed HTTP case ledger."""

import argparse
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from sign_desktop import select_identity

SOURCE = "38fc27b6626b033c8b84ab64e7bde372c1eb5d5c"
STUDY = Path("docs/performance/experiments/m2max-ready-prefix-submission")
ATTEMPT = "20261211T224522Z-4e7b0b04"


def sha(path):
    """Hash the exact file bytes recorded by the measurement journal."""
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def sign_runtime(root, work, binaries, identity, profile, keychain):
    """Keep the measured inputs and sign runnable copies for library validation."""
    submission = work / "executables"
    submission.mkdir()
    for name in binaries:
        runtime = root / "runtime" / name
        original = root / "measured" / name
        original.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(runtime, original)
        subprocess.run(
            [
                "/usr/bin/codesign",
                "--force",
                "--options",
                "runtime",
                "--timestamp",
                "--sign",
                identity,
                runtime,
            ],
            check=True,
        )
        subprocess.run(
            ["/usr/bin/codesign", "--verify", "--strict", runtime], check=True
        )
        shutil.copy2(runtime, submission / runtime.name)
    zipped = work / "executables.zip"
    subprocess.run(
        ["/usr/bin/ditto", "-c", "-k", submission, zipped], check=True
    )
    result = json.loads(
        subprocess.check_output(
            [
                "xcrun",
                "notarytool",
                "submit",
                zipped,
                "--keychain-profile",
                profile,
                "--keychain",
                keychain,
                "--wait",
                "--output-format",
                "json",
            ]
        )
    )
    if result.get("status") != "Accepted":
        raise ValueError(f"Research runtime notarization failed: {result}")
    return {
        "submission_id": result["id"],
        "status": result["status"],
        "submitted_zip_sha256": sha(zipped),
    }


def package(checkout, build, output, identity, profile, keychain):
    """Copy only reviewed inputs and verify their digests before archiving."""
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        root = work / "EvonInfer-M2-Max-Research"
        source = root / "source"
        source.mkdir(parents=True)
        archive = work / "source.tar"
        subprocess.run(
            [
                "git",
                "-C",
                checkout,
                "archive",
                "--output",
                archive,
                SOURCE,
                "--",
                "src",
                "native",
                "scripts",
                "pyproject.toml",
                "uv.lock",
                "LICENSE",
                "LICENSES",
                "NOTICE",
                "THIRD_PARTY_NOTICES.md",
                STUDY,
                "docs/evidence/m2max-candidate-release-source-timing.json",
            ],
            check=True,
        )
        with tarfile.open(archive) as tar:
            tar.extractall(source, filter="data")

        def read(rel):
            return json.loads((source / STUDY / rel).read_bytes())

        run = Path("attempts") / ATTEMPT
        review = read("review.json")
        if (
            sha(source / STUDY / run / "receipt.json")
            != review["attempts"][ATTEMPT]
            or sha(source / STUDY / run / "cases.json")
            != review["evidence"][str(STUDY / run / "cases.json")]
        ):
            raise ValueError(
                "Reviewed receipt or case ledger checksum mismatch"
            )
        receipt = read(run / "receipt.json")
        cases = read(run / "cases.json")
        pins = {
            "native/bin/nano": receipt["inputs_sha256"]["worker"],
            "fusion/release/libnano_inferd_core.dylib": receipt[
                "inputs_sha256"
            ]["fusion"],
            **{"bundle/" + k: v for k, v in cases["bundle_files"].items()},
        }
        for name, expected in pins.items():
            dest = root / "runtime" / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(build / name, dest)
            if sha(dest) != expected:
                raise ValueError(
                    f"Research artifact differs from the measured input: {name}"
                )
        signing = sign_runtime(
            root,
            work,
            ("native/bin/nano", "fusion/release/libnano_inferd_core.dylib"),
            identity,
            profile,
            keychain,
        )
        (root / "identity.json").write_text(
            json.dumps(
                dict(
                    source=SOURCE,
                    hardware=cases["hardware"],
                    measured_files=pins,
                    files={name: sha(root / "runtime" / name) for name in pins},
                    executable_notarization=signing,
                ),
                indent=2,
            )
            + "\n"
        )
        for name in (
            "run_frozen_agent.py",
            "M2-Max-Agent.command",
            "RESEARCH.md",
        ):
            shutil.copy2(Path(__file__).parent / "research" / name, root / name)
        os.chmod(root / "M2-Max-Agent.command", 0o755)
        output.parent.mkdir(exist_ok=True, parents=True)
        with (
            output.open("wb") as raw,
            gzip.GzipFile(
                filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=6
            ) as stream,
            tarfile.open(fileobj=stream, mode="w|") as tar,
        ):
            for path in sorted(root.rglob("*")):
                info = tar.gettarinfo(str(path), str(path.relative_to(work)))
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                if info.isfile():
                    with path.open("rb") as src:
                        tar.addfile(info, src)
                else:
                    tar.addfile(info)
    output.with_name(output.name + ".sha256").write_text(
        f"{sha(output)}  {output.name}\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkout", "build", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--developer-id", required=True)
    p.add_argument("--notary-profile", required=True)
    p.add_argument("--notary-keychain", required=True, type=Path)
    args = p.parse_args()
    package(
        args.checkout,
        args.build,
        args.output,
        select_identity(args.developer_id),
        args.notary_profile,
        args.notary_keychain,
    )
