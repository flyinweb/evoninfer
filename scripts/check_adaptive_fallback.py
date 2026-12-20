"""AX-08/09. Remove the calibration helper from a private copy and grade recovery."""

import json
import os
import shutil
import sys
import tempfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import check_guarded_recovery as grader
import guarded_recovery as recovery
import measure_adaptive_mma as adaptive
import measure_guarded_mma as guarded
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha


def inspect_copy(folder):
    """Check all required files in the private reader, including the missing one."""
    manifest = load(folder / adaptive.metal_route.MARKER)
    require(
        set(manifest["assets"]) == set(adaptive.metal_route.ASSETS),
        "Missing asset declaration",
    )
    result = {}
    for name, expected in manifest["assets"].items():
        file = folder / name
        require(not file.is_symlink(), "Invalid reader symlink")
        result[name] = sha(file) if file.exists() else None
        require(
            result[name] == (None if name == "evon-metal-check" else expected),
            "The expected isolated fault was not present",
        )
    return result


def run(path):
    """Keep the real model and reader. Only the companion executable is missing."""
    stage = adaptive.DESTINATION
    original = guarded.warm.study.screen_mac16.server
    with tempfile.TemporaryDirectory(dir=stage.parent) as tmp:
        folder = Path(tmp) / "llama"
        shutil.copytree(stage, folder, symlinks=True)
        (folder / "evon-metal-check").unlink()
        capture = Path(tmp) / "probe.json"

        @contextmanager
        def serve(driver, tier, target_only, data, **kwargs):
            data["assets_before"] = inspect_copy(folder)
            try:
                with original(
                    driver, tier, target_only, data, **kwargs
                ) as client:
                    row = data["long_request"] = {}
                    text, calls = guarded.warm.study.study.ask(
                        client, guarded.warm.primer(), row
                    )
                    row.update(text=text, parts=calls)
                    save(path, data)
                    yield client
            finally:
                data["assets_after"] = inspect_copy(folder)
                if capture.is_file():
                    data["probe"] = load(capture)
                save(path, data)

        with (
            patch.dict(
                os.environ, AX09_CAPTURE=str(capture), AX09_COPY=str(folder)
            ),
            patch.object(guarded, "FOLDER", folder),
            patch.object(guarded, "__file__", __file__),
            patch.object(guarded.warm.study.screen_mac16, "server", serve),
        ):
            recovery.run(path)


def audit(path):
    """Revalidate raw responses, the denied calibration and the loaded module."""
    study = path.parents[1]
    plan = read_plan(study)
    status, _ = read_receipt(path, plan, sha(study / "plan.json"))
    receipt = load(path / "receipt.json")
    hashes = receipt["inputs_sha256"]
    data = load(path / "cases.json")
    control = load(ROOT / plan["inputs"]["admitted_service"])
    original = plan["workload"] == "iq1-missing-probe-v1"
    proof = study / "driver.py.txt" if original else Path(__file__)
    reason = "FileNotFoundError" if original else "ValueError"
    if not original:
        expected = {
            name: None if name == "evon-metal-check" else hashes[name]
            for name in adaptive.metal_route.ASSETS
        }
        require(
            data["assets_before"] == data["assets_after"] == expected,
            "Reader contents do not match isolated fault",
        )
    require(
        status == "complete"
        and plan["workload"] in ("iq1-missing-probe-v1", "iq1-missing-probe-v2")
        and plan["command"]
        == [
            ".venv/bin/python",
            "-u",
            "scripts/check_adaptive_fallback.py",
            "{output}",
        ]
        and not receipt.get("patch_sha256")
        and not receipt["untracked_source_sha256"]
        and hashes["fallback"] == sha(proof)
        and all(
            sha(ROOT / plan["inputs"][k]) == digest
            for k, digest in hashes.items()
            if k != "fallback" and not plan["inputs"][k].startswith(".build/")
        )
        and data["host"] == receipt["hardware"] == control["host"]
        and data["simulated_ram"] is True
        and data["startup"]["hardware"]
        == dict(data["host"], ram_bytes=16 << 30)
        and data["startup"]["status"] == "pass"
        and data["startup"]["id"] != control["startup"]["id"]
        and data["startup"]["active"] == control["startup"]["active"]
        and data["metal_sha256"]
        == hashes["libggml-metal.so"]
        == control["metal_sha256"]
        and data["probe"]["choice"]
        == dict(rows=[], reason="Calibration unavailable: " + reason),
        "Wrong worker, binary or fallback",
    )
    row = data["long_request"]
    require(
        row["input_sha256"] == fingerprint(guarded.warm.primer())
        and row["prompt"] == 27841
        and row["cached"] == 0
        and row["done"]
        and row["finish"] == "stop"
        and not row["parts"]
        and row["text"] == control["primer"]["text"] == "READY",
        "Invalid long response",
    )
    passed = Counter()
    for i, (row, case) in enumerate(
        zip(data["rows"], recovery.fixtures(), strict=True)
    ):
        body, expected = recovery.request(i, *case)
        guard = row["guard"]
        require(
            row["case"] == list(case)
            and row["input_sha256"] == fingerprint(body)
            and row["same_worker"] is True
            and guard["blocked"] is False
            and 0 < guard["peak_bytes"] <= guard["limit_bytes"] == 12 << 30,
            "Changed request, worker or guard",
        )
        grader.grade(row, case, expected)
        passed[case[-1]] += 1
    require(passed == dict(schema=8, limit=8, recover=16), "Missing cases")
    return dict(
        passed=passed,
        prompt=27841,
        peak_bytes=max(r["guard"]["peak_bytes"] for r in data["rows"]),
        product_qualified=False,
    )


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        adaptive.DESTINATION = guarded.FOLDER = Path(os.environ["AX09_COPY"])
        raise SystemExit(adaptive.worker())
    if sys.argv[1] == "--audit":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
