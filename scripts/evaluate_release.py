"""Run all four built-in suites against a live server and export their grades."""

import argparse
import hashlib
import json
from pathlib import Path

from nanoagent import config
from nanoagent.evaluation import Runs
from nanoagent.store import Store


def main():
    """Keep case IDs, timings, grades and request counts with exact fixture hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--allow-code-tests",
        action="store_true",
        required=True,
        help="Run generated Python in the supported local macOS grader.",
    )
    args = parser.parse_args()
    store = Store()
    runner = Runs(store, args.url, config.api_key(), args.allow_code_tests)
    suites = []
    with (config.build_dir() / "native/bin/nano").open("rb") as binary:
        digest = hashlib.file_digest(binary, "sha256").hexdigest()
    for name in ("agent-tools", "gsm8k", "aider-python", "long-iteration"):
        key = runner.start(name, None, "off")
        runner.thread.join()
        run = store.get("runs", key)
        cases = []
        for case in run["cases"]:
            entry = {
                k: case[k]
                for k in ("id", "passed", "detail", "elapsed_ms", "turns")
                if k in case
            }
            entry["request_count"] = len(case["requests"])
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
                dict(native_sha256=digest, reasoning="off", suites=suites),
                indent=2,
            )
            + "\n"
        )
        temp.replace(args.output)
        print(name, run["passed"], "/", run["total"], flush=True)


if __name__ == "__main__":
    main()
