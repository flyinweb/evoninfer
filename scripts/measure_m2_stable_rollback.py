"""Test bounded resident speculation against a stable single-launch Q4 control."""

import argparse
import json
import os
from pathlib import Path

from desktop_download import digest
from experiments.joint_verify import oracle
from measure_m2_state import capture
from perf_journal import save

from evoninfer import config, hardware, model_files


def main():
    """Compare target and draft state at three boundaries without changing eligibility."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    ref = Path(os.environ["EVON_EIGHT_BUILD"]).resolve()
    challenger = Path(os.environ["EVON_STABLE_RESIDENT"]).resolve()
    stable_record = (
        Path(__file__).resolve().parents[1]
        / "docs/performance/experiments/m2max-hyper-gate-path/attempts/20261210T212129Z-3001d644/cases.json"
    )
    checked = json.loads(stable_record.read_bytes())
    if (
        hardware.identity() != checked["hardware"]
        or digest(ref / "native/bin/nano") != checked["native_sha256"]
        or {
            f.name: digest(f) for f in (ref / "bundle").iterdir() if f.is_file()
        }
        != checked["bundle_files"]
    ):
        raise ValueError("The reference hardware or stabilized worker changed")
    for role, path in (
        ("MLX Q4", config.model_path("target")),
        ("DFlash2", config.model_path("draft")),
    ):
        for entry in model_files.catalog()[role]["files"]:
            model_files.verify_file(path / entry["path"], entry, lambda: None)
    os.environ["EVON_M2_EIGHT_PATH"] = "vector"
    report = dict(
        hardware=checked["hardware"],
        control_sha256=checked["native_sha256"],
        candidate_sha256=digest(challenger / "native/bin/nano"),
    )
    oracle(
        ref,
        challenger,
        ref / "bundle",
        challenger / "bundle",
        report,
        lambda: save(args.output, report),
        serial_oracle=True,
        resident=True,
        resident_states=capture,
    )
    source = report["oracle"]["arms"][0]
    controls = {r["kind"]: r for r in source["cases"]}
    for arm in report["oracle"]["arms"]:
        for row in arm["cases"]:
            reference = controls[row["kind"]]
            row["state_comparison"] = {}
            for field in (
                "first_state",
                "continuation_state",
                "following_state",
            ):
                left, right = reference[field], row[field]
                if (
                    left["target"].keys() != right["target"].keys()
                    or len(left["target"]) != 102
                ):
                    raise ValueError("Incomplete saved native target tensors")
                row["state_comparison"][field] = dict(
                    position_equal=left["position"] == right["position"],
                    different_targets=[
                        k
                        for k in left["target"]
                        if left["target"][k] != right["target"][k]
                    ],
                    draft_equal=left["draft_physical_sha256"]
                    == right["draft_physical_sha256"],
                )
            row["same_following_scores"] = all(
                reference["following"][k] == row["following"][k]
                for k in ("prefill_logits_sha256", "final_logits_sha256")
            )
    save(args.output, report)


if __name__ == "__main__":
    main()
