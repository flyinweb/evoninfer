"""Exercise Work compaction across the real Harness and authenticated model hop."""

import os
from functools import partial
from pathlib import Path

import pytest

from evoninfer.bot import executable


@pytest.mark.browser
@pytest.mark.parametrize("project", [False, True])
def test_work_checkpoint_round_trip(system, tmp_path, monkeypatch, project):
    """Cause real automatic compaction with deterministic synthetic model turns."""
    from playwright.sync_api import sync_playwright

    from evoninfer import bot_gateway

    if not executable():
        pytest.skip("Install the Bot extra")
    monkeypatch.setattr(system.backend, "context", 32768)
    execute = system.backend.execute
    observe = bot_gateway.BotGateway._model
    ingress, turns = [], []

    async def capture(self, req, *args, **kwargs):
        ingress.append(
            (
                req.headers.get("X-EvonWork-Compaction"),
                req.headers.get("X-EvonWork-Checkpoints"),
            )
        )
        return await observe(self, req, *args, **kwargs)

    def model(body):
        result = execute(body)
        history = body["messages"]
        if not body.get("tools"):
            return result
        last = str(history[-1]["content"])
        if "acting as a compaction engine" in last:
            answer = "The saved project receipt is ZQ-482."
        else:
            answer = "Turn complete " + str(len(turns))
            if not turns:
                answer += "\n\n" + ("Example reference material. " * 2200)
        turns.append(body)
        result["choices"] = [
            dict(
                index=0,
                message=dict(role="assistant", content=answer),
                finish_reason="stop",
            )
        ]
        if len(turns) == 1:
            result["usage"].update(
                prompt_tokens=24600, completion_tokens=3200, total_tokens=27800
            )
        return result

    monkeypatch.setattr(bot_gateway.BotGateway, "_model", capture)
    if project:
        monkeypatch.setattr(
            bot_gateway,
            "BotGateway",
            partial(bot_gateway.BotGateway, project_checkpoints=True),
        )
    monkeypatch.setattr(system.backend, "execute", model)
    with sync_playwright() as browsers:
        chrome = (
            os.environ.get("CHROMIUM_PATH")
            or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        )
        if not Path(chrome).is_file():
            chrome = browsers.chromium.executable_path
        if not Path(chrome).is_file():
            pytest.skip("Install Chromium")
        browser = browsers.chromium.launch(executable_path=chrome)
        page = browser.new_page(
            locale="en-US", viewport={"width": 1440, "height": 900}
        )
        page.set_default_timeout(20000)
        page.goto(system.studio.launch_url())
        page.get_by_label("Working folder", exact=True).fill(str(tmp_path))
        page.get_by_role("button", name="Open workspace", exact=True).click()
        agent = page.frame_locator("#bot-client").frame_locator("iframe")
        agent.get_by_role("button", name="Continue", exact=True).click()
        editor = agent.locator("[contenteditable=true]").first
        for number in range(3):
            editor.fill(
                "Remember the project receipt ZQ-482. "
                + "This is a unique local project note. " * 80
                if not number
                else "Recall my project receipt now. " + str(number)
            )
            editor.press("Enter")
            agent.locator(
                f'[data-turn-tail="{number + 1}"][data-actions-reveal]'
            ).last.wait_for()
        page.get_by_role("button", name="Model activity").click()
        page.locator(".bot-calls b").filter(
            has_text="History summary · Completed"
        ).first.wait_for()
        calls = system.studio.bot.status()["calls"]
        summaries = [c for c in calls if c.get("purpose") == "compaction"]
        assert summaries and any("purpose" not in c for c in calls)
        assert "ZQ-482" not in str(calls)
        browser.close()
    summaries = [
        body
        for body in turns
        if "acting as a compaction engine"
        in str(body["messages"][-1]["content"])
    ]
    assert summaries and summaries[0]["max_tokens"] == 2048
    assert summaries[0]["tools"] == turns[0]["tools"]
    assert all(
        t["function"]["name"] != "compact_conversation"
        for t in turns[-1]["tools"]
    )
    assert any(flag == "1" for flag, _ in ingress)
    assert any(marks for _, marks in ingress) is project
    assert any(
        m.get("role") == ("tool" if project else "user")
        and "The saved project receipt is ZQ-482." in str(m.get("content"))
        for b in turns
        if b not in summaries
        for m in b["messages"]
    )
