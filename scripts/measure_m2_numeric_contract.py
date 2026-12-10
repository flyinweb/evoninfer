"""Diagnose a repeated math-grade difference without recording model prose."""

import argparse
import hashlib
import json
import os
import re
import urllib.request
from array import array
from decimal import Decimal
from itertools import zip_longest
from pathlib import Path

from transformers import AutoTokenizer

from check_m2_uplift import reviewed
from desktop_download import digest
from measure_m2_quality_replay import FingerprintClient
from measure_m2_recurrent_source import source_server
from perf_journal import save

from evoninfer import config, datasets, hardware, model_files
from evoninfer.evaluation import grade_case


class SerialVerification(urllib.request.BaseHandler):
    """Request single-token target verification on the designated diagnostic arms."""

    def http_request(self, request):
        body = json.loads(request.data)
        body["nanoattention_options"] = {"verify_cap": 1}
        request.data = json.dumps(body).encode()
        return request


class NumericClient(FingerprintClient):
    """Keep the visible reply in the measuring process for local token comparison."""

    def turn(self, msgs, tools=(), cap=768):
        reply = super().turn(msgs, tools, cap)
        self.visible = reply.get("content") or ""
        return reply


def final_numbers(text, expected):
    """Summarize the final line without disclosing its prose or changing the grade."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    found = re.findall(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?", last)
    numbers = [v.replace(",", "") for v in found]
    return dict(
        has_marker="####" in last,
        numeric_literals=numbers[-4:],
        terminal_literal_matches=bool(
            numbers and Decimal(numbers[-1]) == Decimal(expected)
        ),
        trailing_punctuation=last.endswith((".", "!", "?")),
    )


def first_difference(left, right):
    """Locate the earliest difference in separately tokenized API-visible strings."""
    for position, (a, b) in enumerate(zip_longest(left, right)):
        if a != b:
            return dict(
                zero_based_position=position,
                original_token=a,
                candidate_token=b,
            )
    return None


def main():
    """Compare both ordinary gates and a serial verification reference twice."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    ref, _ = reviewed(args.replay)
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
            "Expected the worker and archive from the matched quality replay"
        )
    for role, path in (
        ("MLX Q4", config.model_path("target")),
        ("DFlash2", config.model_path("draft")),
    ):
        for file in model_files.catalog()[role]["files"]:
            model_files.verify_file(path / file["path"], file, lambda: None)
    suite = datasets.get(None, "gsm8k")
    if datasets.checksum(suite) != ref["fixtures"]["gsm8k"]:
        raise ValueError("The fixture changed")
    case = next(c for c in suite["cases"] if c["id"] == "gsm-111")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_path("target"), local_files_only=True
    )
    report = dict(
        hardware=ref["hardware"],
        native_sha256=ref["native_sha256"],
        bundle_files=ref["bundle_files"],
        replay_sha256=digest(args.replay),
        fixture=case["id"],
        expected=case["expected"],
        arms=[],
    )
    save(args.output, report)
    words = []
    for name in (
        "original",
        "vector",
        "serial",
        "serial",
        "vector",
        "original",
    ):
        gate = "vector" if name == "vector" else "original"
        arm = dict(
            profile=name, wire_verify_cap=1 if name == "serial" else None
        )
        report["arms"].append(arm)
        save(args.output, report)
        with source_server(
            build,
            gate,
            ["--context", "16384", "--agent-profile", "throughput"],
            instrument=True,
        ) as (url, key, home):
            warm = FingerprintClient(url, key, "warmup")
            reply = warm.turn(
                [dict(role="user", content="Reply only with 42.")], cap=32
            )
            arm["warmup_passed"] = (reply.get("content") or "").strip() == "42"
            save(args.output, report)
            if not arm["warmup_passed"]:
                words.append(None)
                continue
            metrics = home / "gate-counts.jsonl"
            client = NumericClient(url, key, "quality-replay-" + case["id"])
            if name == "serial":
                client.http.add_handler(SerialVerification())
            with metrics.open() as log:
                log.seek(0, 2)
                grade = grade_case(client, case)
                native = [json.loads(line) for line in log.readlines()]
            ids = tokenizer.encode(client.visible, add_special_tokens=False)
            words.append(ids)
            if (
                len(client.turns) != 1
                or not native
                or any(r["qwen4_m2max_archive_misses"] for r in native)
            ):
                raise ValueError(
                    "Missing a measured reply or special-purpose pipeline"
                )
            matched = [
                next(c for c in a["cases"] if c["id"] == case["id"])["turns"][0]
                for a in ref["arms"]
                if a["profile"] == gate
            ]
            if any(
                client.turns[0]["input_sha256"] != r["input_sha256"]
                for r in matched
            ):
                raise ValueError("The API question or grading contract changed")
            arm.update(
                passed=grade["passed"],
                turn=client.turns[0],
                native=native,
                visible_tokens=len(ids),
                visible_tokens_sha256=hashlib.sha256(
                    array("I", ids).tobytes()
                ).hexdigest(),
                final_line=final_numbers(client.visible, case["expected"]),
                reproduced_reviewed_reply=client.turns[0]["response_sha256"]
                in {r["response_sha256"] for r in matched},
            )
            save(args.output, report)
            print(
                name,
                arm["passed"],
                arm["visible_tokens"],
                arm["final_line"],
                flush=True,
            )
    report["comparisons"] = [
        dict(
            original_arm=i,
            candidate_arm=j,
            first_changed_visible_token=first_difference(words[i], words[j]),
        )
        for i, j in [(0, 1), (5, 4), (0, 2), (5, 3), (2, 1), (3, 4)]
        if words[i] is not None and words[j] is not None
    ]
    save(args.output, report)


if __name__ == "__main__":
    main()
