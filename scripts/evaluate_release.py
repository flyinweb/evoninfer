"""Run all four built-in suites against a live server and export their grades."""

import argparse
import hashlib
import json
from pathlib import Path

from evoninfer import config
from evoninfer.evaluation import Runs
from evoninfer.store import Store


def main():
    """Keep case IDs, timings, grades and request counts with exact fixture hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument(
        "--binary",
        type=Path,
        help="Record the SHA-256 of this operator-supplied local engine binary.",
    )
    available = ("agent-tools", "gsm8k", "aider-python", "long-iteration")
    parser.add_argument("--dataset", action="append", choices=available)
    parser.add_argument(
        "--effort", choices=("off", "low", "high", "xhigh"), default="off"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--allow-code-tests",
        action="store_true",
        help="Run generated Python in the supported local macOS grader.",
    )
    args = parser.parse_args()
    selected = args.dataset or available
    if "aider-python" in selected and not args.allow_code_tests:
        parser.error("Aider Python requires --allow-code-tests")
    store = Store()
    runner = Runs(store, args.url, config.api_key(), args.allow_code_tests)
    suites = []
    digest = None
    if args.binary:
        with args.binary.open("rb") as binary:
            digest = hashlib.file_digest(binary, "sha256").hexdigest()
    for name in selected:
        key = runner.start(name, None, args.effort)
        runner.thread.join()
        run = store.get("runs", key)
        cases = []
        for case in run["cases"]:
            entry = {
                k: case[k]
                for k in (
                    "id",
                    "passed",
                    "detail",
                    "elapsed_ms",
                    "turns",
                    "attempts",
                )
                if k in case
            }
            entry["request_count"] = len(case["requests"])
            entry["completion_tokens_by_request"] = [
                r.get("usage", {}).get("completion_tokens")
                for r in case["requests"]
            ]
            cases.append(entry)
        suites.append(
            dict(
                dataset=name,
                fixture_sha256=run["digest"],
                passed=run["passed"],
                total=run["total"],
                status=run["status"],
                cases=cases,
            )
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix(".partial")
        temp.write_text(
            json.dumps(
                dict(
                    local_reference_sha256=digest,
                    reasoning=args.effort,
                    suites=suites,
                ),
                indent=2,
            )
            + "\n"
        )
        temp.replace(args.output)
        print(name, run["passed"], "/", run["total"], flush=True)


if __name__ == "__main__":
    main()
