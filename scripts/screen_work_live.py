"""Run an isolated Work conversation to natural compaction with real IQ1 usage."""

import json
import os
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import screen_mac16
from agent_32k_cases import archive, sha
from aiohttp import web
from check_agent_32k import require
from perf_journal import save
from playwright.sync_api import sync_playwright

from evoninfer import hardware, memory
from evoninfer.bot_gateway import BotGateway
from evoninfer.studio import StudioServer

RECEIPT = "AG-72F9-HQ4"
RECALL = (
    "Return only the exact release receipt I supplied at the start of this "
    "conversation. No quotes, no formatting, no tools."
)


def notes():
    """Use synthetic text only. Never repeat the receipt after the opening."""
    text = archive()
    start = 0
    for i in range(14):
        end = text.index("\n# services/", start + (21500 if not i else 2800))
        intro = (
            f"Remember the release receipt {RECEIPT} throughout this conversation. "
            if not i
            else ""
        )
        yield (
            intro
            + "Here is another read-only repository excerpt. Do not use any tools. "
            + "Read the excerpt silently and reply only OK.\n"
            + text[start:end]
            + "\nEnd of excerpt. Reply only OK."
        )
        start = end


def inspect_events(raw):
    """Observe the original stream without admitting any action to Work."""
    parts, usage, finish = [], {}, None
    done = False
    for line in raw.splitlines():
        if not line.startswith(b"data:"):
            continue
        value = line[5:].strip()
        if value == b"[DONE]":
            done = True
            break
        event = json.loads(value)
        require("error" not in event, "Model error")
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            require(
                not delta.get("tool_calls") and not delta.get("function_call"),
                "Unexpected tool call blocked",
            )
            parts.append(delta.get("content") or "")
            finish = choice.get("finish_reason") or finish
    text = "".join(parts).strip()
    require(done and finish == "stop" and text, "Missing or incomplete reply")
    require(
        "<tool_call" not in text and "<function=" not in text, "Tool markup"
    )
    return dict(
        prompt=usage["prompt_tokens"],
        output=usage["completion_tokens"],
        answer_sha256=sha(text),
        contains_receipt=RECEIPT in text,
        exact_receipt=text == RECEIPT,
        acknowledged=text == "OK",
    )


def drive(studio, data, check):
    """Exercise the real bundled UI and let Harness choose the summary turn."""
    with sync_playwright() as browser_api:
        browser = browser_api.chromium.launch(
            executable_path="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        )
        try:
            page = browser.new_page(
                locale="en-US", viewport={"width": 1440, "height": 900}
            )
            page.set_default_timeout(30000)
            page.goto(studio.launch_url())
            page.get_by_role(
                "button", name="Open workspace", exact=True
            ).click()
            work = page.frame_locator("#bot-client").frame_locator("iframe")
            work.get_by_role("button", name="Continue", exact=True).click()
            editor = work.locator("[contenteditable=true]").first

            def submit(number, text):
                before = len(data["streams"])
                data["inputs"].append(sha(text))
                editor.fill(text)
                editor.press("Enter")
                work.locator(
                    f'[data-turn-tail="{number}"][data-actions-reveal]'
                ).last.wait_for(timeout=240000)
                check()
                require(
                    not data["blocked"], "Unusable or unexpected model output"
                )
                require(len(data["streams"]) > before, "No model response")
                return data["streams"][before:]

            for number, text in enumerate(notes(), 1):
                submit(number, text)
                if any(r["summary"] for r in data["streams"]):
                    responses = submit(number + 1, RECALL)
                    data["recalled"] = any(
                        r["exact_receipt"] and not r["summary"]
                        for r in responses
                    )
                    data["visible"] = work.get_by_text(
                        RECEIPT, exact=True
                    ).last.is_visible()
                    return
            data["recalled"] = False
        finally:
            browser.close()


def run(output):
    """Start fresh source services with the standard IQ1 low-memory plan."""
    host = hardware.identity()
    require(
        not output.exists()
        and host["ram_bytes"] == 96 << 30
        and host["chip"] == "Apple M2 Max"
        and memory.pressure() == 1,
        "Unexpected host or output",
    )
    data = dict(
        host=host,
        simulated_ram=True,
        inputs=[],
        streams=[],
        blocked=[],
        recalled=False,
    )

    async def observe(self, req, remote):
        # Buffer only in this measurement harness. Never dispatch a generated tool.
        raw = await remote.read()
        try:
            row = inspect_events(raw)
        except (KeyError, TypeError, ValueError) as error:
            data["blocked"].append(type(error).__name__)
            raise web.HTTPBadGateway(
                text="Blocked by the read-only diagnostic"
            ) from error
        row["summary"] = req.headers.get("X-EvonWork-Compaction") == "1"
        data["streams"].append(row)
        return web.Response(
            body=raw, content_type="text/event-stream"
        ), "complete"

    original = BotGateway._stream

    async def restrict(self, req, remote, *args, **kwargs):
        if req.path.startswith("/_model/") and req.method == "POST":
            data["blocked"].append("nonstream")
            raise web.HTTPBadGateway(text="Expected a stream")
        return await original(self, req, remote, *args, **kwargs)

    save(output, data)
    try:
        with (
            patch.dict(os.environ, SCREEN_MAC16="iq1-compact"),
            screen_mac16.server(
                screen_mac16.__file__, 16, False, data, expected_draft=False
            ) as engine,
            tempfile.TemporaryDirectory() as home,
            patch.dict(
                os.environ,
                EVONINFER_HOME=home,
                EVONINFER_API_KEY=engine.headers["Authorization"].removeprefix(
                    "Bearer "
                ),
            ),
            patch.object(BotGateway, "_model_stream", observe),
            patch.object(BotGateway, "_stream", restrict),
            StudioServer(0, str(engine.base_url).rstrip("/") + "/v1") as studio,
        ):

            def check():
                guard = (
                    engine.get("/nano/diagnostics")
                    .raise_for_status()
                    .json()["memory_guard"]
                )
                data["guard"] = guard
                save(output, data)
                require(
                    not guard["blocked"]
                    and 0
                    < guard["peak_bytes"]
                    <= guard["limit_bytes"]
                    == 12 << 30
                    and memory.pressure() == 1,
                    "Guard failed",
                )
                print(
                    len(data["inputs"]),
                    len(data["streams"]),
                    [r["prompt"] for r in data["streams"][-3:]],
                    flush=True,
                )

            worker = threading.Thread(target=studio.serve_forever, daemon=True)
            worker.start()
            try:
                check()
                drive(studio, data, check)
            finally:
                studio.shutdown()
                worker.join()
    finally:
        save(output, data)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
