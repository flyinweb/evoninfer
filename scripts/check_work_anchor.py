"""Exercise private prefix reuse through a real local Work gateway and GGUF reader."""

import argparse
import contextlib
import json
import secrets
import tempfile
import threading
from pathlib import Path

import httpx
from measure_paged_agent import SYSTEM, TOOLS, sha

from evoninfer import config, hardware, memory, model_files, paged_model
from evoninfer.api import create_server
from evoninfer.bot_gateway import BotGateway
from evoninfer.client import calls, tool_result
from evoninfer.connection import Connection
from evoninfer.engine import gguf
from evoninfer.engine.host import close_backend
from evoninfer.instance import model_lease
from evoninfer.store import Store


def check_workspace(connection, tickets):
    """Use fresh private receipts and no client-supplied cache key."""
    gateway = BotGateway(connection, config.MODEL, context=16384)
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
            if (index == 0 and cached != 0) or (index and cached < 2000):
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


def main():
    """Run an isolated smoke test without starting a persistent server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", type=Path)
    parser.add_argument("--tier", type=int, choices=(16, 32), default=16)
    args = parser.parse_args()
    variant = paged_model.VARIANT if args.tier == 16 else paged_model.BALANCED
    model = paged_model.files(model_files.locations(variant)[0])[0]
    limit = (args.tier * 3 // 4) << 30
    reader = paged_model.reader(
        hardware.identity(),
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
        backend = gguf.GgufBackend(
            args.reader,
            model,
            dict(context=16384, slots=1, max_tokens=4096, effort="off"),
            limit,
            reader=reader,
        )
        backend.guard = memory.MemoryGuard(backend, limit)
        stack.callback(close_backend, backend)
        key = secrets.token_urlsafe(32)
        server = stack.enter_context(
            create_server(0, backend, key, Store(Path(temp) / "test.db"))
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        stack.callback(thread.join)
        stack.callback(server.shutdown)
        connection = Connection(
            f"http://127.0.0.1:{server.server_port}/v1", key
        )
        check_workspace(connection, ["Q-871", "Q-872", "Q-873"])
        check_workspace(connection, ["Q-873"])


if __name__ == "__main__":
    main()
