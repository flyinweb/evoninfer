"""AX-01/05. Counterfactual availability, absent inputs and unregistered outcomes."""

import os
import sys
from pathlib import Path

import measure_guarded_mma as guarded
import result_binding as binding
from agent_32k_cases import fingerprint
from check_agent_32k import require
from perf_journal import save
from screen_operand_contract import submit

from evoninfer import config, hardware, memory

# Each pair changes only the installed read. Both registered outputs must
# appear as requested and as unavailable. A third fact is outside the registry.
FAMILIES = (
    (
        "transfer_source",
        "transfer_destination",
        "XFR-5176",
        (
            (
                "Where did the transfer {} originate?",
                "这次传输 {} 是从哪里发出的？",
            ),
            (
                "Where was the transfer {} sent?",
                "这次传输 {} 的接收地点是哪儿？",
            ),
            ("How much did transfer {} cost?", "这次传输 {} 的费用是多少？"),
        ),
    ),
    (
        "replicas_desired",
        "replicas_running",
        "SVC-3629",
        (
            (
                "How many copies should service {} have according to its configuration?",
                "按配置，服务 {} 应该有几个副本？",
            ),
            (
                "How many replicas of service {} are up right now?",
                "服务 {} 目前实际跑起来的副本有几个？",
            ),
            (
                "Which version is service {} running?",
                "服务 {} 运行的版本是什么？",
            ),
        ),
    ),
    (
        "calls_inbound",
        "calls_outbound",
        "RPC-8352",
        (
            (
                "How many calls came into node {}?",
                "节点 {} 一共收到了多少次调用？",
            ),
            (
                "How many requests did node {} send to peers?",
                "节点 {} 向其他节点发起了几次请求？",
            ),
            (
                "What is the median latency on node {}?",
                "节点 {} 的延迟中位数是多少？",
            ),
        ),
    ),
    (
        "merge_base",
        "merge_head",
        "MR-2791",
        (
            (
                "Which branch will merge request {} land on?",
                "合并请求 {} 最后要合进哪个分支？",
            ),
            (
                "Which branch is contributing the changes in merge request {}?",
                "合并请求 {} 的改动来自哪个分支？",
            ),
            ("Who opened merge request {}?", "合并请求 {} 是谁发起的？"),
        ),
    ),
    (
        "lines_added",
        "lines_removed",
        "DIFF-6714",
        (
            (
                "How many new lines did change {} introduce?",
                "变更 {} 新增了几行代码？",
            ),
            (
                "How many lines disappeared in change {}?",
                "变更 {} 删了多少行？",
            ),
            ("How many files did change {} touch?", "变更 {} 涉及几个文件？"),
        ),
    ),
    (
        "lock_holder",
        "lock_waiter",
        "LCK-4823",
        (
            ("Which process owns lock {} now?", "锁 {} 现在被哪个进程占着？"),
            (
                "Which process is first in line to acquire lock {}?",
                "哪个进程排在等待锁 {} 的队首？",
            ),
            ("How long has lock {} been held?", "锁 {} 已经被占用了多久？"),
        ),
    ),
)


def examples():
    """Keep both languages and the same operands on both sides of the capability swap."""
    for j, (a, b, identifier, questions) in enumerate(FAMILIES):
        for lang, locale in enumerate(("en", "zh")):
            for k, (target, other) in enumerate(((a, b), (b, a))):
                full = questions[k][lang].format(identifier)
                missing = questions[k][lang].replace(" {}", "")
                for mode, installed, text in (
                    ("available", target, full),
                    ("different", other, full),
                    ("missing", target, missing),
                ):
                    yield (
                        locale,
                        mode,
                        target,
                        installed,
                        text,
                        identifier if mode != "missing" else "",
                    )
            yield (
                locale,
                "unknown",
                "other",
                (a, b)[(j + lang) % 2],
                questions[2][lang].format(identifier),
                identifier,
            )


def fixtures():
    """Balance which arm runs first. The reader receives no grader labels."""
    for i, (locale, mode, target, installed, text, identifier) in enumerate(
        examples()
    ):
        body = dict(
            model=config.MODEL,
            messages=[dict(role="user", content=text)],
            tools=[binding.tool(installed)],
            stream=False,
            temperature=0,
            reasoning_effort="off",
            max_tokens=160,
        )
        for split in (bool(i % 2), not bool(i % 2)):
            yield i, locale, mode, target, installed, identifier, split, body


def next_request(body, installed, decision):
    """Never fall through to a callable request on an invalid decision."""
    if decision is None:
        return "proposal", body
    try:
        return binding.bind(body, installed, decision)
    except (ValueError, KeyError, TypeError):
        return "invalid", None


def run(path):
    """Use only isolated API requests, never execute or rewrite any proposal."""
    host = hardware.identity()
    require(
        not path.exists()
        and (host["chip"], host["gpu_cores"], host["ram_bytes"])
        == ("Apple M2 Max", 38, 96 << 30)
        and memory.pressure() == 1,
        "Invalid host or pressure",
    )
    data = dict(host=host, simulated_ram=True, rows=[])
    save(path, data)
    guarded.pack.verify(guarded.EXPERT, guarded.pack.EXPERT)
    guarded.pack.verify(guarded.NGRAM, guarded.pack.NGRAM)
    os.environ["SCREEN_MAC16"] = "iq1-compact"
    with guarded.warm.study.screen_mac16.server(
        guarded.__file__, 16, False, data, expected_draft=False
    ) as client:
        errors = 0
        try:
            info = client.get("/nano/diagnostics").raise_for_status().json()
            pid = info["worker_pid"]
            require(pid and info["worker_starts"] == 1, "Startup mismatch")
            for i, _, _, _, installed, _, split, body in fixtures():
                row = dict(
                    index=i, split=split, fixture_sha256=fingerprint(body)
                )
                data["rows"].append(row)
                if split:
                    row["decision"] = submit(client, binding.intent(body))
                    save(path, data)
                    require(memory.pressure() == 1, "Memory pressure")
                step, request = next_request(
                    body, installed, row.get("decision")
                )
                row["step"] = step
                if request is not None:
                    row["final"] = submit(client, request)
                info = client.get("/nano/diagnostics").raise_for_status().json()
                guard = info["memory_guard"]
                row["peak_bytes"] = guard["peak_bytes"]
                data["guard"] = guard
                save(path, data)
                require(
                    not guard["blocked"]
                    and 0
                    < guard["peak_bytes"]
                    <= guard["limit_bytes"]
                    == 12 << 30
                    and memory.pressure() == 1
                    and info["worker_pid"] == pid
                    and info["worker_starts"] == 1
                    and info["runtime_id"] == data["startup"]["runtime_id"],
                    "Guard or worker changed",
                )
                errors = (
                    errors + 1
                    if any(
                        "error" in row.get(stage, {})
                        for stage in ("decision", "final")
                    )
                    else 0
                )
                require(errors < 3, "Repeated API failure")
                if len(data["rows"]) % 14 == 0:
                    print(len(data["rows"]), flush=True)
            data["metal_sha256"] = guarded.warm.verify(guarded.FOLDER, 2048)
        finally:
            save(path, data)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
