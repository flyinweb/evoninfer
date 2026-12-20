"""Separate supported routing combinations from physical Metal observations."""

import json

import check_adaptive_fallback
import measure_adaptive_mma
import qualify_adaptive_mma
from perf_journal import ROOT, STUDIES, load, read_plan, read_receipt, sha

from evoninfer import mac_profiles


def coverage(root=ROOT / STUDIES):
    """Attribute evidence to physical hardware only, never the simulated tier."""
    table = {
        ("Apple " + p["chip"], p["ram"] << 30): {
            "chip": p["chip"],
            "ram_gib": p["ram"],
            "default_profile": p["profile"],
            "probes": [],
            "fault_checks": [],
            "service_attempts": [],
        }
        for p in mac_profiles.profiles()
    }
    others = []
    for file in sorted(root.glob("mac*-adaptive-*/plan.json")):
        plan = read_plan(file.parent)
        probe = plan["workload"] == "mac-adaptive-mma-v1"
        fault = plan["workload"] in (
            "iq1-missing-probe-v1",
            "iq1-missing-probe-v2",
        )
        if not (
            probe or fault or plan["workload"].startswith("mac16-adaptive-")
        ):
            continue
        for path in sorted((file.parent / "attempts").glob("*")):
            status, _ = read_receipt(path, plan, sha(file))
            receipt = load(path / "receipt.json")
            device = receipt["hardware"]
            cell = table.get((device["chip"], device["ram_bytes"]))
            record = dict(
                attempt=path.name,
                status=status,
                chip=device["chip"],
                ram_bytes=device["ram_bytes"],
                gpu_cores=device["gpu_cores"],
                os_build=receipt["os_build"],
                module=receipt["inputs_sha256"].get("libggml-metal.so"),
            )
            if status == "complete":
                if fault:
                    if plan["workload"] == "iq1-missing-probe-v1":
                        record["audit"] = "rejected"
                    else:
                        record["passed"] = check_adaptive_fallback.audit(path)[
                            "passed"
                        ]
                    record["simulated_ram"] = True
                elif probe:
                    record["votes"] = qualify_adaptive_mma.audit(path)["votes"]
                else:
                    audit = measure_adaptive_mma.audit(path)
                    record["simulated_ram"] = load(path / "cases.json")[
                        "simulated_ram"
                    ]
                    record["repeat_pass"] = audit["repeat_pass"]
                    record["cold_pass"] = audit["cold_pass"]
            if cell is None:
                others.append(record)
            else:
                category = (
                    "probes"
                    if probe
                    else "fault_checks"
                    if fault
                    else "service_attempts"
                )
                cell[category].append(record)
    return dict(
        catalog=list(table.values()),
        outside_catalog=others,
        scope="Source diagnostics only. No signed hardware qualification.",
    )


if __name__ == "__main__":
    print(json.dumps(coverage(), indent=2))
