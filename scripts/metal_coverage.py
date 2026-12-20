"""Separate supported routing combinations from physical Metal observations."""

import json

import adaptive_endurance
import adaptive_prefix_transition
import adaptive_reader_exit
import check_adaptive_fallback
import measure_adaptive_mma
import qualify_adaptive_mma
from check_mac16_targets import COLD_LIMIT_S, cold_pass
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
            "endurance": [],
            "service_attempts": [],
        }
        for p in mac_profiles.profiles()
    }
    others = []
    for file in sorted(root.glob("mac*-adaptive-*/plan.json")):
        plan = read_plan(file.parent)
        endurance = plan["workload"] == "adaptive-iq1-endurance-v1"
        probe = plan["workload"] == "mac-adaptive-mma-v1"
        interrupted = plan["workload"] == "adaptive-iq1-interruption-v1"
        transition = plan["workload"] == "adaptive-iq1-prefix-transition-v2"
        fault = (
            interrupted
            or transition
            or plan["workload"]
            in (
                "iq1-missing-probe-v1",
                "iq1-missing-probe-v2",
            )
        )
        if not (
            probe
            or fault
            or endurance
            or plan["workload"].startswith("mac16-adaptive-")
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
                if endurance:
                    result = adaptive_endurance.audit(path)
                    record.update(
                        simulated_ram=load(path / "cases.json")[
                            "simulated_ram"
                        ],
                        screen_pass=result["screen_pass"],
                        passed=result["passed"],
                        peak_bytes=result["peak_bytes"],
                        elapsed_s=result["elapsed_s"],
                    )
                elif transition:
                    result = adaptive_prefix_transition.audit(path)
                    record.update(
                        workload=plan["workload"],
                        simulated_ram=True,
                        **result,
                    )
                elif interrupted:
                    result = adaptive_reader_exit.audit(path)
                    record.update(
                        workload=plan["workload"],
                        simulated_ram=True,
                        exit_gate_pass=result["exit_gate_pass"],
                        closed_errors=result["closed_errors"],
                        exact_recoveries=result["exact_recoveries"],
                        fresh_scopes=result["fresh_scopes"],
                        disk_profile=result["disk_profile"],
                        peak_bytes=result["peak_bytes"],
                    )
                elif fault:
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
                    record["historical_under_40s"] = audit["cold_pass"]
                    record["cold_limit_s"] = COLD_LIMIT_S
                    record["cold_pass"] = cold_pass(audit)
            if cell is None:
                others.append(record)
            else:
                if endurance:
                    cell["endurance"].append(record)
                elif probe:
                    cell["probes"].append(record)
                elif fault:
                    cell["fault_checks"].append(record)
                else:
                    cell["service_attempts"].append(record)
    return dict(
        catalog=list(table.values()),
        outside_catalog=others,
        scope="Source diagnostics only. No signed hardware qualification.",
    )


if __name__ == "__main__":
    print(json.dumps(coverage(), indent=2))
