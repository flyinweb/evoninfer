"""Exercise private prefix reuse through a real local Work gateway and GGUF reader."""

import argparse
import contextlib
import json
import os
import secrets
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import httpx
from measure_paged_agent import SYSTEM, TOOLS, sha, ticket_system
from prime_agent_prefix import prime

from evoninfer import config, hardware, memory, model_files, paged_model
from evoninfer.api import create_server
from evoninfer.bot_gateway import BotGateway
from evoninfer.client import calls, tool_result
from evoninfer.connection import Connection
from evoninfer.engine import gguf
from evoninfer.engine.host import close_backend
from evoninfer.instance import model_lease
from evoninfer.store import Store


def check_workspace(connection, tickets, *, workspace=None, restored=False):
    """Use fresh private receipts and no client-supplied cache key."""
    gateway = BotGateway(
        connection, config.MODEL, context=16384, prefix_workspace=workspace
    )
    gateway.start()
    with (
        contextlib.closing(gateway),
        httpx.Client(
            base_url=f"http://127.0.0.1:{gateway.port}",
            headers={"Authorization": "Bearer " + gateway.model_token},
            timeout=180,
            trust_env=False,
        ) as client,
    ):

        def ask(messages):
            response = client.post(
                "/_model/v1/chat/completions",
                json=dict(
                    model=config.MODEL,
                    messages=messages,
                    tools=TOOLS,
                    max_tokens=128,
                    reasoning_effort="off",
                    temperature=0,
                ),
            )
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"], result["usage"].get(
                "prompt_tokens_details", {}
            ).get("cached_tokens", 0)

        for index, ticket in enumerate(tickets):
            messages = [
                dict(
                    role="system",
                    content=SYSTEM
                    + "".join(
                        f"\nBuild {i}, checksum {sha(str(i).encode())[:8]}, reviewed offline."
                        for i in range(160)
                    ),
                ),
                dict(
                    role="user",
                    content=f'Read CI run {ticket} and report its status and receipt. Use read_ci_run. After the tool returns, reply only with JSON containing "status" and "receipt".',
                ),
            ]
            first, cached = ask(messages)
            tool = calls(first)
            if len(tool) != 1 or tool[0][1:] != (
                "read_ci_run",
                {"ticket": ticket},
            ):
                raise ValueError("Unexpected tool or arguments")
            if cached < 2000 if index or restored else cached != 0:
                raise ValueError(
                    f"Unexpected reuse on ticket {ticket}: {cached}"
                )
            expected = {"status": "passed", "receipt": secrets.token_hex(5)}
            messages.extend(
                [
                    first,
                    tool_result(tool[0][0], tool[0][1], json.dumps(expected)),
                ]
            )
            answer, reused = ask(messages)
            if (
                not reused
                or answer.get("tool_calls")
                or json.loads(answer["content"]) != expected
            ):
                raise ValueError("Missing reuse or incorrect tool observation")
            print(
                f"{ticket} lookup={cached} receipt={reused} verified",
                flush=True,
            )


def serve(stack, server):
    """Close the HTTP listener after its request loop exits."""
    stack.enter_context(server)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    stack.callback(thread.join)
    stack.callback(server.shutdown)
    return server


def check_work_ui(backend, connection, home, chromium):
    """Check three fresh Work sessions through the bundled harness and real tools."""
    from playwright.sync_api import sync_playwright

    from evoninfer.studio import StudioServer

    url, key = connection.credentials()
    work = home / "Receipts"
    work.mkdir()
    prompts = [
        "Read task1.txt and reply with only the content of the file.",
        "Open task2.txt with the read tool and return only the file content.",
        "What is inside task3.txt? Use read and print only its contents.",
    ]
    observed = []
    execute = backend.execute

    def capture(plan):
        result = execute(plan)
        usage = result["usage"]
        message = result["choices"][0]["message"]
        observed.append(
            (
                usage["prompt_tokens_details"]["cached_tokens"],
                [name for _, name, _ in calls(message)],
                message.get("content") or "",
            )
        )
        return result

    with (
        patch.dict(
            os.environ,
            {
                "EVONINFER_HOME": str(home),
                "NANOAGENT_HOME": str(home),
                "EVONINFER_API_KEY": key,
            },
        ),
        patch.object(backend, "execute", capture),
        contextlib.ExitStack() as stack,
        sync_playwright() as pw,
    ):
        studio = serve(stack, StudioServer(0, url))
        browser = pw.chromium.launch(executable_path=chromium)
        page = browser.new_page(locale="en-US", reduced_motion="reduce")
        page.set_default_timeout(90_000)
        page.goto(studio.launch_url())
        page.get_by_label("Working folder", exact=True).fill(str(work))
        page.get_by_role("button", name="Open workspace", exact=True).click()
        agent = page.frame_locator("#bot-client").frame_locator("iframe")
        agent.get_by_role("button", name="Continue", exact=True).click()
        for i, prompt in enumerate(prompts, 1):
            if i > 1:
                agent.get_by_text("New Session", exact=True).first.click()
                agent.locator(
                    '[data-slot="conversation.hero.brand.mark"]'
                ).first.wait_for()
            receipt = "ev-" + secrets.token_hex(5)
            (work / f"task{i}.txt").write_text(receipt)
            editor = agent.locator("[contenteditable=true]").first
            editor.fill(prompt)
            editor.press("Enter")
            agent.locator(
                '[data-chat-turn="1"][data-chat-flow-kind="assistant-step"]'
            ).get_by_text(receipt).last.wait_for()
            agent.locator(
                '[data-turn-tail="1"][data-actions-reveal]'
            ).wait_for()
            if len(observed) != 2 * i:
                raise ValueError(
                    "Expected one file tool call and one answer per session"
                )
            (lookup, tools, _), (answer, extra, text) = observed[-2:]
            if tools != ["read"] or extra or receipt not in text:
                raise ValueError("The answer did not verify a fresh read")
            if (lookup != 0 if i == 1 else lookup < 1024) or not answer:
                raise ValueError(f"Unexpected cache reuse in session {i}")
            print(
                f"Session {i} lookup={lookup} answer={answer} verified",
                flush=True,
            )
        browser.close()


def main():
    """Run an isolated smoke test without starting a persistent server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", type=Path)
    parser.add_argument("--tier", type=int, choices=(16, 32), default=16)
    parser.add_argument(
        "--work-ui",
        action="store_true",
        help="Use the Work window, a temporary folder and three real file reads",
    )
    parser.add_argument(
        "--chromium",
        help="Optional path to an installed Chromium or Chrome executable",
    )
    parser.add_argument(
        "--restart-prefix",
        action="store_true",
        help="Restart both the gateway and the reader between graded tickets",
    )
    parser.add_argument(
        "--simulate-16",
        action="store_true",
        help="Test 16 GiB profile selection on a larger Mac, without performance claims",
    )
    args = parser.parse_args()
    if args.simulate_16 and not args.restart_prefix:
        parser.error("--simulate-16 requires --restart-prefix")
    if args.restart_prefix and (args.tier != 16 or args.work_ui):
        parser.error("Use --restart-prefix with the 16 GB gateway test only")
    variant = paged_model.VARIANT if args.tier == 16 else paged_model.BALANCED
    model = paged_model.files(model_files.locations(variant)[0])[0]
    limit = (args.tier * 3 // 4) << 30
    host = hardware.identity()
    if args.simulate_16:
        if host["ram_bytes"] <= 16 << 30:
            parser.error("Run without --simulate-16 on a physical 16 GiB Mac")
        print(
            f"Simulated 16 GiB selection on a {host['ram_bytes'] >> 30} GiB host"
        )
        host = dict(host, ram_bytes=16 << 30)
    reader = paged_model.reader(
        host,
        limit,
        variant,
        sparse=args.reader.with_name("evon-ple-v1").is_file(),
    )
    if not reader.row_mib or memory.pressure() != 1:
        raise RuntimeError(
            "Use a Splash Metal reader under normal memory pressure"
        )
    with (
        model_lease(config.model_path("target")),
        tempfile.TemporaryDirectory() as temp,
        contextlib.ExitStack() as stack,
    ):
        if args.restart_prefix:
            stack.enter_context(patch.dict(os.environ, EVONINFER_HOME=temp))
        backend = gguf.GgufBackend(
            args.reader,
            model,
            dict(
                context=16384,
                slots=1,
                max_tokens=4096,
                effort="off",
                disk_mib=512 if args.restart_prefix else 0,
            ),
            limit,
            reader=reader,
            study=paged_model.Prefill(True, False, False, False)
            if args.restart_prefix and host["ram_bytes"] != 16 << 30
            else None,
        )
        if args.restart_prefix and host["ram_bytes"] == 16 << 30:
            if not (
                backend.store
                and backend.compact
                and backend.join_tail
                and not backend.fused
            ):
                raise ValueError("Incomplete automatic 16 GiB prefill profile")
            print(
                "Automatic compact prefill, joined tails and persistence verified"
            )
        backend.guard = memory.MemoryGuard(backend, limit)
        stack.callback(close_backend, backend)
        key = secrets.token_urlsafe(32)
        backend.profile = {
            "disk_backed": True,
            "context": 16384,
            "max_tokens": 4096,
        }
        server = serve(
            stack, create_server(0, backend, key, Store(Path(temp) / "test.db"))
        )
        connection = Connection(
            f"http://127.0.0.1:{server.server_port}/v1", key
        )
        if args.restart_prefix:
            workspace = Path(temp) / "project"
            workspace.mkdir()
            check_workspace(connection, ["Q-871"], workspace=workspace)
            if (
                backend.prefix_stats["writes"] != 1
                or not backend.unload_if_idle()
            ):
                raise ValueError(
                    "Missing agent snapshot or worker still running"
                )
            check_workspace(
                connection, ["Q-872"], workspace=workspace, restored=True
            )
            if backend.prefix_stats["reads"] != 1 or backend.worker_starts != 2:
                raise ValueError("Restart did not consume the private snapshot")
            other = Path(temp) / "other"
            other.mkdir()
            check_workspace(connection, ["Q-873"], workspace=other)
            if (
                backend.prefix_stats["reads"] != 1
                or backend.prefix_stats["failures"]
            ):
                raise ValueError(
                    "Unexpected cross-workspace restore or storage failure"
                )
            print(
                "Gateway and worker restart verified, unrelated workspace cold"
            )
            template = dict(
                prompt_cache_key="static-owner-template",
                messages=[ticket_system(80)],
                tools=TOOLS,
                reasoning_effort="off",
            )
            saved = prime(connection, template)
            if saved["writes"] != 1 or not backend.unload_if_idle():
                raise ValueError("Owner precomputation failed")
            loaded = prime(connection, template)
            if (
                loaded["reads"] != 1
                or loaded["failures"]
                or loaded["reused_tokens"] < 512
            ):
                raise ValueError("Owner precomputation did not survive restart")
            print(
                f"Owner precomputation verified, restored {loaded['reused_tokens']} tokens"
            )
            return
        if args.work_ui:
            check_work_ui(backend, connection, Path(temp), args.chromium)
            return
        check_workspace(connection, ["Q-871", "Q-872", "Q-873"])
        check_workspace(connection, ["Q-873"])


if __name__ == "__main__":
    main()
