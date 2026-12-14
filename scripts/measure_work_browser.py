"""Compare fresh Work browser processes on the same offline form. Requires macOS."""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def process_tree(root):
    """Sample this worker and its live descendants, summing RSS as reported by ps."""
    rows = subprocess.check_output(
        ["/bin/ps", "-axo", "pid=,ppid=,rss="], text=True
    )
    sizes = {}
    children = {}
    for row in rows.splitlines():
        pid, parent, rss = map(int, row.split())
        sizes[pid] = rss
        children.setdefault(parent, []).append(pid)
    todo, total, count = [root], 0, 0
    while todo:
        pid = todo.pop()
        if pid in sizes:
            count += 1
            total += sizes[pid]
            todo.extend(children.get(pid, []))
    return total, count


def trial(harness):
    """Record wall time, peak sampled process-tree RSS and a fresh receipt."""
    start = time.monotonic()
    with subprocess.Popen(
        [
            harness / "bin/node",
            ROOT / "scripts/check_work_browser.mjs",
            harness,
            "--measure",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        peak, processes, samples = 0, 0, 0
        while proc.poll() is None:
            tick = time.monotonic()
            rss, count = process_tree(proc.pid)
            peak, processes = max(peak, rss), max(processes, count)
            samples += 1
            if tick - start > 120:
                proc.kill()
                raise TimeoutError("Browser trial exceeded two minutes")
            time.sleep(max(0, 0.05 - (time.monotonic() - tick)))
        stdout, stderr = proc.communicate()
        if proc.returncode:
            raise RuntimeError(stderr[-1200:])
        if processes < 2:
            raise RuntimeError("The sampler missed the live browser child")
        return dict(
            json.loads(stdout),
            peak_tree_rss_mib=round(peak / 1024, 1),
            max_processes=processes,
            samples=samples,
        )


def inputs(control, candidate):
    """Identify both adapters and the exact shared workload."""

    def sha(path):
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest()

    plugin = Path("node/node_modules/@evoninfer/work-browser")
    return {
        "machine": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "memory_bytes": int(
            subprocess.check_output(["sysctl", "-n", "hw.memsize"])
        ),
        "grader_sha256": sha(ROOT / "scripts/check_work_browser.mjs"),
        "candidate_binary_sha256": sha(candidate / plugin / "bin/lightpanda"),
        "adapter_sha256": {
            name: {
                file: sha(harness / plugin / file)
                for file in ("browser.js", "index.js")
            }
            for name, harness in (
                ("control", control),
                ("candidate", candidate),
            )
        },
    }


def main():
    """Run three interleaved pairs and keep every measurement in a JSON ledger."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    runs = []
    report = dict(
        started_at=datetime.now(UTC).isoformat(),
        platform=platform.platform(),
        architecture=platform.machine(),
        control="Playwright MCP 0.0.87, "
        + subprocess.check_output(
            [
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                "--version",
            ],
            text=True,
        ).strip(),
        candidate="Lightpanda 1.0.8 arm64",
        inputs=inputs(args.control, args.candidate),
        runs=runs,
    )
    for label in (
        "control",
        "candidate",
        "candidate",
        "control",
        "control",
        "candidate",
    ):
        try:
            result = trial(getattr(args, label).resolve())
        except Exception as error:
            runs.append({"backend": label, "failed": str(error)})
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            raise
        runs.append(dict(backend=label, **result))
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(label, result, flush=True)


if __name__ == "__main__":
    main()
