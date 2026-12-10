"""Compare the original and vector Q4 gates on identical agent and math requests."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from check_m2_uplift import reviewed
from desktop_download import digest
from measure_m2_recurrent_source import source_server
from perf_journal import save
from recurrent_agent import message_bytes

from evoninfer import config, datasets, hardware, model_files
from evoninfer.client import Client
from evoninfer.evaluation import grade_case


class FingerprintClient(Client):
    """Keep the exact API input and reply identities without storing their text."""

    def __init__(self, url, key, scope):
        super().__init__(url, key, scope, effort="off")
        self.turns = []

    def turn(self, msgs, tools=(), cap=768):
        options = json.dumps(
            [self.effort, cap, tools], sort_keys=True, separators=(",", ":")
        ).encode()
        fingerprint = hashlib.sha256(options)
        calls = {}
        for message in msgs:
            blob = message_bytes(message, calls)
            fingerprint.update(len(blob).to_bytes(8, "big"))
            fingerprint.update(blob)
        record = dict(
            input_sha256=fingerprint.hexdigest(), response_sha256=None
        )
        self.turns.append(record)
        reply = super().turn(msgs, tools, cap)
        record.update(
            response_sha256=hashlib.sha256(
                message_bytes(reply, calls)
            ).hexdigest(),
            completion_tokens=self.requests[-1]["usage"]["completion_tokens"],
        )
        return reply


def main():
    """Run the complete two diagnostic suites with alternating, fresh workers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workloads", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref, _ = reviewed(args.workloads)
    build = Path(os.environ["EVON_EIGHT_BUILD"]).resolve()
    if (
        hardware.identity() != ref["hardware"]
        or digest(build / "native/bin/nano") != ref["native_sha256"]
        or {
            f.name: digest(f)
            for f in (build / "bundle").iterdir()
            if f.is_file()
        }
        != ref["bundle_files"]
    ):
        raise ValueError(
            "Hardware or the graded worker and Metal library changed"
        )
    for role, path in (
        ("MLX Q4", config.model_path("target")),
        ("DFlash2", config.model_path("draft")),
    ):
        for model_file in model_files.catalog()[role]["files"]:
            model_files.verify_file(
                path / model_file["path"], model_file, lambda: None
            )
    suites = [datasets.get(None, k) for k in ("agent-tools", "gsm8k")]
    fingerprints = {
        r["dataset"]: r["fixture_sha256"] for r in ref["suites"]["suites"]
    }
    if any(datasets.checksum(s) != fingerprints[s["id"]] for s in suites):
        raise ValueError("The diagnostic fixtures changed")
    report = dict(
        hardware=ref["hardware"],
        native_sha256=ref["native_sha256"],
        bundle_files=ref["bundle_files"],
        fixtures={s["id"]: fingerprints[s["id"]] for s in suites},
        graded_workloads_sha256=digest(args.workloads),
        arms=[],
    )
    save(args.output, report)
    for profile in ("original", "vector", "vector", "original"):
        arm = dict(profile=profile, cases=[])
        report["arms"].append(arm)
        save(args.output, report)
        with source_server(
            build,
            profile,
            ["--context", "16384", "--agent-profile", "throughput"],
            instrument=True,
        ) as (url, key, home):
            warm = FingerprintClient(url, key, "warmup")
            reply = warm.turn(
                [dict(role="user", content="Reply only with 42.")], cap=32
            )
            arm["warmup"] = dict(
                passed=(reply.get("content") or "").strip() == "42",
                turns=warm.turns,
            )
            save(args.output, report)
            if not arm["warmup"]["passed"]:
                continue
            metrics = home / "gate-counts.jsonl"
            with metrics.open() as log:
                log.seek(0, 2)
                for suite in suites:
                    for case in suite["cases"]:
                        client = FingerprintClient(
                            url, key, "quality-replay-" + case["id"]
                        )
                        try:
                            grade = grade_case(client, case)
                            result = {
                                "passed": grade["passed"],
                                "detail": grade["detail"],
                            }
                        except (OSError, ValueError, RuntimeError) as exc:
                            result = {
                                "passed": False,
                                "error": type(exc).__name__,
                            }
                        native = [json.loads(line) for line in log.readlines()]
                        arm["cases"].append(
                            dict(
                                dataset=suite["id"],
                                id=case["id"],
                                turns=client.turns,
                                native=native,
                                **result,
                            )
                        )
                        save(args.output, report)
            print(
                profile,
                sum(c["passed"] for c in arm["cases"]),
                "/",
                len(arm["cases"]),
                flush=True,
            )


if __name__ == "__main__":
    main()
