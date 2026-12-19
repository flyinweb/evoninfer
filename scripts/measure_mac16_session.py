"""AX-02/09. Replay an edited task after RAM displacement and disk eviction."""

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import agent_32k_cases as cases
import check_agent_32k as grade
import measure_agent_32k as study
import screen_mac16
from check_agent_32k import require
from measure_32k_branch import verify_worker
from perf_journal import ROOT, load, read_plan, read_receipt, save, sha

from evoninfer import hardware, memory
from evoninfer.engine.gguf import GgufBackend

STUDY = ROOT / "docs/performance/experiments/mac16-session-handoff"
PHASES = ("seed", "repeat", "fork", "changed", "restore", "evicted")
CONTINUOUS = ("repeat", "fork")


def fixture(kind, phase):
    """Put only frozen synthetic modules in the reusable pre-user segment."""
    messages, tools = cases.fixture(kind)
    repo = messages[1]["content"]
    start = repo.index(
        "\n# CI routing record"
        if kind == "agent"
        else "\n# services/billing/enforce.py"
    )
    end = repo.index("\n# services/billing/rule_", start)
    record = repo[start:end]
    repo = repo[:start] + repo[end:]
    split = repo.index("# services/billing/rule_0192.py")
    position = repo.index("\n# services/billing/rule_0462.py")
    header = repo[len("Repository snapshot\n") : split]
    if phase == "changed":
        require(
            header.count("return amount > 700\n") == 1, "Missing dependency"
        )
        header = header.replace(
            "return amount > 700\n", "return amount > 701\n"
        )
    if phase in ("seed", "repeat"):
        record = record.replace("CI-94217", "CI-84271").replace("8371", "9184")
    messages[0]["content"] += "\nProject reference examples:\n" + header
    messages[1]["content"] = (
        "Repository snapshot\n"
        + repo[split:position]
        + record
        + repo[position:]
    )
    return messages, tools


def payload(kind, messages, tools):
    """Hold the private workspace name and caller constant across edits."""
    return dict(
        cases.payload(kind, messages, tools),
        prompt_cache_key="session-handoff-v1",
    )


def grader(phase):
    """Require the exact seed or fork value and its own independently derived receipt."""
    if phase not in ("seed", "repeat"):
        return cases.apply

    def original(kind, name, args):
        if kind == "agent":
            require(
                name == "read_ci_run" and args == {"ticket": "CI-84271"},
                "Wrong original lookup",
            )
            return dict(status="passed", receipt=cases.sha("CI-84271")[:12])
        require(
            kind == "code"
            and name == "replace_line"
            and args
            == dict(
                path="services/billing/enforce.py",
                old="return amount > 9184",
                new="return amount >= 9184",
            ),
            "Wrong original edit",
        )
        before = "def over_limit(amount):\n    return amount > 9184\n"
        after = before.replace(args["old"], args["new"])
        require(
            after == "def over_limit(amount):\n    return amount >= 9184\n",
            "Wrong diff",
        )
        return dict(status="fixed", receipt=cases.sha(after)[:12])

    return original


def worker():
    """Instrument the private restore boundary. Only the last task trims its test cache."""
    root = Path(os.environ["HANDOFF_DIR"])
    original = GgufBackend._restore
    execute = GgufBackend.execute

    def run(self, plan):
        marker = root / "evict"
        if marker.exists() and plan[0].get("evon_agent_anchor"):
            require(
                self.store.root.parent.resolve()
                == Path(os.environ["EVONINFER_HOME"]).resolve()
                and self.store.root.parent.resolve().parent
                == root.parent.resolve(),
                "Cache is outside isolated state",
            )
            marker.unlink()
            count = len(list(self.store.root.glob("*.state")))
            self.store.trim(self.store.limit)
            require(
                not list(self.store.root.glob("*.state")), "Eviction failed"
            )
            self.native.prefix_scope = None
            save(root / "evicted.json", dict(entries=count))
        return execute(self, plan)

    def observed(self, reader, request, scope):
        if (
            not request.get("evon_agent_anchor")
            or len(request["messages"]) != 2
        ):
            return original(self, reader, request, scope)
        stop = threading.Event()
        samples = []

        def sample():
            host, rss = memory.usage_bytes(os.getpid())
            child, worker_rss = memory.usage_bytes(reader.process.pid)
            if None not in (host, rss, child, worker_rss):
                samples.append(max(host + child, rss + worker_rss))

        def monitor():
            while not stop.wait(0.005):
                sample()

        thread = threading.Thread(target=monitor, daemon=True)
        sample()
        thread.start()
        start = time.monotonic()
        try:
            return original(self, reader, request, scope)
        finally:
            elapsed = time.monotonic() - start
            stop.set()
            thread.join()
            sample()
            save(
                root / "stage.json",
                dict(
                    wall_s=elapsed,
                    samples=len(samples),
                    before=samples[0],
                    peak=max(samples),
                    after=samples[-1],
                ),
            )

    sys.argv.extend(["--gguf-prefill", "branch-32k"])
    with (
        patch.object(GgufBackend, "_restore", observed),
        patch.object(GgufBackend, "execute", run),
    ):
        return study.worker()


def run(output):
    """Collect every stage once, retaining failed requests and exact cache deltas."""
    host = hardware.identity()
    require(
        not output.exists()
        and (host["ram_bytes"], host["chip"], host["gpu_cores"])
        == (96 << 30, "Apple M2 Max", 38)
        and memory.pressure() == 1,
        "Host or output",
    )
    data = dict(host=host, simulated_ram=True, cases=[])

    def persist():
        save(output, data)

    persist()
    try:
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, HANDOFF_DIR=tmp),
            screen_mac16.server(
                __file__, 16, False, data, expected_draft=False
            ) as client,
        ):
            verify_worker(4)
            root = Path(tmp)

            def diagnostics():
                info = client.get("/nano/diagnostics").raise_for_status().json()
                guard = data["guard"] = info["memory_guard"]
                require(
                    info["agent_prefix"]["enabled"]
                    and info["worker_starts"] == 1
                    and not guard["blocked"]
                    and 0
                    < guard["peak_bytes"]
                    <= guard["limit_bytes"]
                    == screen_mac16.LIMIT
                    and memory.pressure() == 1,
                    "Pressure, guard or worker mismatch",
                )
                return info["agent_prefix"]

            for kind in cases.KINDS:
                for phase in PHASES:
                    before = diagnostics()
                    (root / "stage.json").unlink(missing_ok=True)
                    if phase == "evicted":
                        (root / "evict").touch()
                    row = dict(kind=kind, phase=phase, passed=False, calls=[])
                    data["cases"].append(row)
                    persist()
                    try:
                        with (
                            patch.object(
                                study,
                                "fixture",
                                lambda name, p=phase: fixture(name, p),
                            ),
                            patch.object(study, "payload", payload),
                            patch.object(study, "apply", grader(phase)),
                        ):
                            study.run_case(client, row, persist)
                    except Exception as exc:
                        row["error"] = str(exc)[:160]
                    if (root / "stage.json").exists():
                        row["stage"] = load(root / "stage.json")
                    if phase == "evicted" and (root / "evicted.json").exists():
                        row["evicted"] = load(root / "evicted.json")
                        (root / "evicted.json").unlink()
                    after = diagnostics()
                    row["disk"] = {
                        k: after[k] - before[k]
                        for k in (
                            "reads",
                            "read_bytes",
                            "writes",
                            "write_bytes",
                            "failures",
                        )
                    }
                    persist()
                    print(
                        kind,
                        phase,
                        row["passed"],
                        row.get("error", ""),
                        row["calls"][0].get("cached"),
                        row["disk"],
                        flush=True,
                    )
                    require(
                        "stage" not in row
                        or row["stage"]["peak"] <= screen_mac16.LIMIT,
                        "Restore exceeded budget",
                    )
                    require(
                        all(call.get("done") for call in row["calls"]),
                        "Transport failure",
                    )
    finally:
        persist()


def audit(path):
    """Regrade the full session without a running engine or model weights."""
    plan = read_plan(STUDY)
    status, digest = read_receipt(path, plan, sha(STUDY / "plan.json"))
    require(
        status == "complete"
        and digest
        and plan["workload"] == "mac16-session-handoff-v1",
        "Incomplete run",
    )
    receipt = load(path / "receipt.json")
    for key in (
        "session",
        "grade",
        "agent_32k_cases.py",
        "measure_agent_32k.py",
        "driver16",
        "branch",
    ):
        require(
            receipt["inputs_sha256"][key] == sha(ROOT / plan["inputs"][key]),
            "Changed fixture or driver",
        )
    data = load(path / "cases.json")
    active = data["startup"]["active"]
    guard = data["guard"]
    require(
        data["host"] == receipt["hardware"]
        and data["host"]["ram_bytes"] == 96 << 30
        and data["simulated_ram"] is True
        and data["startup"]["hardware"]
        == dict(data["host"], ram_bytes=16 << 30)
        and data["startup"]["status"] == "pass"
        and active["recurrent_checkpoints"] == 4
        and active["prompt_microbatch"] == 512
        and active["persistent_prefix"]
        and active["context"] == 32768
        and active["slots"] == 1
        and active["weights"] == "GGUF UD-IQ1_S"
        and not active["dflash"]
        and not guard["blocked"]
        and 0
        < guard["peak_bytes"]
        <= guard["limit_bytes"]
        == active["engine_limit_bytes"]
        == 12 << 30,
        "Wrong profile",
    )
    return compare(data["cases"])


def compare(rows):
    """Require parity, actual eviction, isolated invalidation, and a measured restore."""
    require(
        [(x["kind"], x["phase"]) for x in rows]
        == [(k, p) for k in cases.KINDS for p in PHASES],
        "Incomplete sequence",
    )
    report = {}
    for kind in cases.KINDS:
        indexed = {x["phase"]: x for x in rows if x["kind"] == kind}
        metrics = {}
        for phase, row in indexed.items():
            body = payload(kind, *fixture(kind, phase))
            with patch.object(grade, "apply", grader(phase)):
                metrics[phase] = grade.validate_turns(
                    row, cases.fingerprint(body)
                )
            disk = row["disk"]
            hit = phase == "restore"
            miss = phase in ("seed", "changed", "evicted")
            require(
                disk["failures"] == 0
                and disk["reads"] == int(hit)
                and disk["writes"] == int(miss)
                and (disk["read_bytes"] > 0) == hit
                and (disk["write_bytes"] > 0) == miss,
                "Incorrect disk behavior",
            )
            cached = row["calls"][0]["cached"]
            require(
                cached == 0 if miss else cached > 0,
                "Incorrect prefix isolation or reuse",
            )
            sample = row["stage"]
            require(
                sample["samples"] >= 2
                and 0 < sample["wall_s"] <= row["calls"][0]["wall_s"]
                and 0 < sample["before"] <= sample["peak"] <= screen_mac16.LIMIT
                and 0 < sample["after"] <= sample["peak"],
                "Invalid restore sample",
            )
        require(
            indexed["evicted"]["evicted"]["entries"] >= 1
            and indexed["restore"]["disk"]["read_bytes"]
            == indexed["seed"]["disk"]["write_bytes"],
            "Missing eviction or wrong checkpoint",
        )
        for phases in (("seed", "repeat"), ("fork", "restore", "evicted")):
            require(
                len({indexed[p]["calls"][0]["input_sha256"] for p in phases})
                == 1,
                "Changed replay input",
            )

        def rate(phases, metrics=metrics):
            return sum(metrics[p]["tokens"] for p in phases) / sum(
                metrics[p]["wall_s"] for p in phases
            )

        report[kind] = dict(
            continuous=rate(CONTINUOUS),
            with_cold=rate(("seed", *CONTINUOUS)),
            full=rate(PHASES),
            by_phase=metrics,
        )
    return report


if __name__ == "__main__":
    if sys.argv[1] == "--worker":
        raise SystemExit(worker())
    if sys.argv[1] == "--check":
        print(json.dumps(audit(Path(sys.argv[2])), indent=2))
    else:
        run(Path(sys.argv[1]))
