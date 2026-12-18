"""Screen experimental readers in isolated processes with a real 12 GiB guard."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import measure_agent_32k as study
from agent_32k_cases import KINDS, WINDOW
from check_agent_32k import require, validate_case
from perf_journal import ROOT, save, sha

from evoninfer import hardware, memory, model_files
from evoninfer import paged_model as pm

ARMS = ("iq1-compact", "iq1-draft", "iq2-q8")
DRAFT = ROOT / ".build/iq1-lab"
LIMIT = 12 << 30


def worker():
    """Permit an experimental combination only in this private child."""
    name = os.environ["SCREEN_MAC16"]
    require(name in ARMS and sys.argv[2] == "16", "Unexpected arm")
    if name == "iq1-compact":
        sys.argv.extend(["--gguf-prefill", "cold-32k"])
    elif name == "iq1-draft":
        (path,) = pm.files(DRAFT, pm.DRAFT)
        item = model_files.catalog()[pm.DRAFT]["files"][0]
        require("sha256:" + sha(path) == item["digest"], "Draft mismatch")
        sys.argv.extend(["--gguf-draft", str(DRAFT)])
        select = pm.reader

        def draft_reader(host, budget, variant, *, draft, **kwargs):
            require(variant == pm.VARIANT and draft == path, "Wrong draft")
            target = select(host, budget, variant, **kwargs)
            require(target.metal and target.row_mib == 64, "Missing PLE")
            return pm.Reader(variant, True, 64, 512, draft, host["ram_bytes"])

        pm.reader = draft_reader
    else:
        sys.argv.extend(["--gguf-variant", pm.BALANCED])
        pm.MINIMUM = {**pm.MINIMUM, pm.BALANCED: LIMIT}
        configure = pm.Reader.configure

        def q8(reader, argv):
            require(reader.variant == pm.BALANCED, "Wrong target")
            return configure(reader, argv) + [
                "--cache-type-k",
                "q8_0",
                "--cache-type-v",
                "q8_0",
            ]

        pm.Reader.configure = q8
    return study.worker()


def main(output):
    """Keep the startup report, generated arguments and every failed attempt."""
    host = hardware.identity()
    require(
        not output.exists()
        and host["ram_bytes"] == 96 << 30
        and host["chip"] == "Apple M2 Max"
        and host["gpu_cores"] == 38,
        "Use the reference Mac and fresh output",
    )
    data = dict(schema="evoninfer.mac16-screen.v1", host=host, arms=[])

    def persist():
        save(output, data)

    for name in ARMS:
        require(memory.pressure() == 1, "Memory pressure")
        arm = dict(name=name, simulated_ram=True, tier=16, cases=[])
        data["arms"].append(arm)
        persist()
        try:
            with (
                patch.object(study, "__file__", __file__),
                patch.dict(os.environ, SCREEN_MAC16=name),
                study.server(
                    16, False, arm, expected_draft=name == "iq1-draft"
                ) as client,
            ):
                active = arm["startup"]["active"]
                require(
                    active["weights"]
                    == (pm.BALANCED if name == "iq2-q8" else pm.VARIANT)
                    and active["context"] == WINDOW
                    and active["max_tokens"] == 4096
                    and active["engine_limit_bytes"] == LIMIT,
                    "Wrong active profile",
                )
                for kind in KINDS:
                    case = dict(kind=kind, passed=False, calls=[])
                    arm["cases"].append(case)
                    persist()
                    try:
                        study.run_case(client, case, persist)
                        validate_case(case)
                        require(
                            case["calls"][0]["cached"] == 0,
                            "Unexpected prefix hit",
                        )
                    except Exception as exc:
                        case.update(passed=False, error=str(exc)[:160])
                    guard = (
                        client.get("/nano/diagnostics")
                        .raise_for_status()
                        .json()["memory_guard"]
                    )
                    arm["guard"] = guard
                    persist()
                    print(
                        name,
                        kind,
                        case["passed"],
                        case.get("error"),
                        guard["peak_bytes"],
                        flush=True,
                    )
                    require(
                        not guard["blocked"]
                        and 0
                        < guard["peak_bytes"]
                        <= guard["limit_bytes"]
                        == LIMIT
                        and memory.pressure() == 1,
                        "Memory guard or pressure",
                    )
        except Exception as exc:
            arm["error"] = str(exc)[:160]
            print(name, arm["error"], flush=True)
        finally:
            persist()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        raise SystemExit(worker())
    main(Path(sys.argv[1]))
