"""Exercise the bundled agent, its two origins and the shared inference connection."""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from evoninfer.bot import Bot, executable
from evoninfer.connection import Connection
from evoninfer.http import RequestError

ROOT = Path(__file__).resolve().parents[1]


def start_bot(system, folder):
    pytest.importorskip("aiohttp")
    if executable() is None:
        pytest.skip("Install the Bot extra")
    bot = system.studio.bot
    assert bot.start(str(folder))["starting"]
    for _ in range(180):
        status = bot.status()
        if status["ready"] or status["error"]:
            break
        time.sleep(0.2)
    assert status["ready"], status["error"]
    return bot


def test_modes_and_preferences_require_studio_session(system):
    from test_studio import login

    assert httpx.get(system.base + "/api/bot").status_code == 401
    assert httpx.get(system.base + "/bot/frame").status_code == 401
    with login(system) as client:
        assert client.get("/api/settings").json()["mode"] == "bot"
        assert (
            client.get("/api/settings").json()["workspace_guide_seen"] is False
        )
        assert (
            client.post(
                "/api/settings/workspace-guide", json={"seen": False}
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/api/settings/workspace-guide", json={"seen": True}
            ).status_code
            == 200
        )
        assert (
            client.get("/api/settings").json()["workspace_guide_seen"] is True
        )
        for key, value in (("mode", "server"), ("tone", "light")):
            assert (
                client.post(
                    "/api/settings/" + key, json={key: value}
                ).status_code
                == 200
            )
            assert client.get("/api/settings").json()[key] == value
            assert (
                client.post(
                    "/api/settings/" + key, json={key: "invalid"}
                ).status_code
                == 400
            )
        assert (
            client.post("/api/bot/start", json={"workspace": 7}).status_code
            == 400
        )
        assert client.get("/bot/frame").status_code == 409
        assert (
            client.post(
                "/api/bot/recording", json={"enabled": "no"}
            ).status_code
            == 400
        )


def test_real_harness_gateway_and_shared_identity(
    system, tmp_path, monkeypatch
):
    bot = start_bot(system, tmp_path)
    second = Bot(system.store, system.studio.connection, 23456)
    gateway = bot.gateway
    assert second.status()["instance"] == bot.status()["instance"]
    assert second.start(str(tmp_path))["ready"]
    different = Bot(
        system.store, Connection(system.url, "another-owner-key-123"), 23457
    )
    assert different.status()["conflict"] and not different.status()["ready"]
    with pytest.raises(RequestError, match="Reconnect"):
        different.start(str(tmp_path))
    port, ticket = second.entry()
    with httpx.Client(
        base_url=f"http://127.0.0.1:{port}", timeout=10
    ) as client:
        assert client.get("/").status_code == 401
        assert client.post("/_control/status", json={}).status_code == 403
        assert (
            client.get("/_entry", params={"ticket": ticket}).status_code == 303
        )
        assert (
            client.get("/_entry", params={"ticket": ticket}).status_code == 401
        )
        page = client.get("/")
        assert page.status_code == 200 and "harness-theme.css" in page.text
        assert (
            "http://127.0.0.1:23456" in page.headers["Content-Security-Policy"]
        )
        assert (
            system.key not in page.text and gateway.model_token not in page.text
        )
        assert (
            client.get(
                "/", headers={"Origin": "https://example.org"}
            ).status_code
            == 403
        )
        assert client.get("/_model/v1/models").status_code == 401
        scoped = {"Authorization": "Bearer " + gateway.model_token}
        assert (
            client.get("/_model/v1/models", headers=scoped).status_code == 200
        )
        assert (
            client.get("/_model/nano/diagnostics", headers=scoped).status_code
            == 404
        )
        assert (
            client.get("/", headers={"Host": "untrusted.invalid"}).status_code
            == 403
        )
        second.record(False)
        assert not gateway.recording and not second.status()["calls"]
        second.record(True)
    activity = gateway._activity
    monkeypatch.setattr(
        gateway,
        "_activity",
        lambda: {
            k: v for k, v in activity().items() if k != "workspace_protocol"
        },
    )
    assert second.status()["update_required"] and not second.status()["ready"]
    with pytest.raises(RequestError, match="Reopen"):
        second.entry()
    with pytest.raises(RequestError, match="Reopen"):
        second.start(str(tmp_path))
    assert not gateway.stop_requested.is_set()
    monkeypatch.setattr(gateway, "_activity", activity)
    second.close()
    assert bot.status()["ready"]
    bot.close()
    assert not bot.status()["ready"] and not (bot.root / "active.json").exists()


def test_gateway_retries_only_a_reply_budget_rejected_before_generation(
    system, monkeypatch
):
    pytest.importorskip("aiohttp")
    from evoninfer.bot_gateway import BotGateway
    from evoninfer.config import MODEL

    gateway = BotGateway(
        system.studio.connection, MODEL, maximum=1024, context=8192
    )
    sent = []
    budget_error = "prompt plus reserved committed output exceeds context"

    def prepare(body):
        sent.append(body["max_tokens"])
        assert body["prompt_cache_key"] == gateway.prompt_cache_key
        assert body["prompt_cache_key"] not in (gateway.model_token, system.key)
        assert "reasoning_effort" not in body
        if body["max_tokens"] > 64:
            raise RequestError(budget_error)
        assert (
            body["tools"][0]["function"]["description"]
            == "read(file_path, limit?). Read a file."
        )
        return body

    monkeypatch.setattr(system.backend, "prepare", prepare)
    gateway.start()
    try:
        url = f"http://127.0.0.1:{gateway.port}/_model/v1/chat/completions"
        headers = {"Authorization": "Bearer " + gateway.model_token}
        tool = {
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["file_path"],
                },
            },
        }
        body = {
            "model": MODEL,
            "messages": [{"role": "user", "content": "Read a file"}],
            "max_tokens": 17,
            "tools": [tool],
        }
        with httpx.Client(headers=headers) as client:
            assert client.post(url, json=body).status_code == 200
            assert sent == [1024, 256, 64] and system.backend.entered.is_set()
            sent.clear()
            result = client.post(
                url, json=body, headers={"X-EvonWork-Compaction": "1"}
            )
            assert result.status_code == 200 and sent == [17]
            sent.clear()
            system.backend.entered.clear()
            budget_error = "invalid template"
            assert client.post(url, json=body).status_code == 400
            assert sent == [1024] and not system.backend.entered.is_set()
            from evoninfer.vendor.qwen4_adapter import ContextLengthExceeded

            def input_overflow(body):
                sent.append(body["max_tokens"])
                raise ContextLengthExceeded(8192, 12112, body["max_tokens"])

            monkeypatch.setattr(system.backend, "prepare", input_overflow)
            sent.clear()
            response = client.post(url, json=body)
            assert response.status_code == 400 and sent == [1024]
            error = response.json()["error"]
            assert error["code"] == "context_length_exceeded"
            assert (
                "12112" in error["message"]
                and "Workspace essentials" in error["message"]
            )
            assert "Save and restart" in error["message"]
            assert (
                client.post(
                    url, json={**body, "tools": ["malformed"]}
                ).status_code
                == 400
            )
            assert client.post(url, content=b"bad JSON").status_code == 400
            assert sent == [1024]
    finally:
        gateway.close()


@pytest.mark.parametrize("has_answer", [True, False])
def test_local_chat_stream_requires_text_or_a_tool_call(
    system, monkeypatch, has_answer
):
    pytest.importorskip("aiohttp")
    from evoninfer.bot_gateway import BotGateway
    from evoninfer.config import MODEL

    execute = system.backend.execute

    def reply(body):
        assert body["reasoning_effort"] == "high"
        result = execute(body)
        choice = result["choices"][0]
        choice["message"] = {
            "role": "assistant",
            "reasoning_content": "Checking.",
            "content": "Paris" if has_answer else "",
        }
        choice["finish_reason"] = "stop" if has_answer else "length"
        return result

    monkeypatch.setattr(system.backend, "execute", reply)
    gateway = BotGateway(system.studio.connection, MODEL)
    gateway.start()
    try:
        response = httpx.post(
            f"http://127.0.0.1:{gateway.port}/_model/v1/chat/completions",
            headers={"Authorization": "Bearer " + gateway.model_token},
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": "Which city?"}],
                "stream": True,
                "reasoning_effort": "high",
            },
        )
        response.raise_for_status()
        assert ('"Paris"' in response.text) == has_answer
        assert ("[DONE]" in response.text) == has_answer
        assert ("before answering" in response.text) != has_answer
    finally:
        # The client can receive EOF before the request handler records its outcome.
        gateway.close()
    assert gateway.calls[0]["outcome"] == (
        "complete" if has_answer else "empty_reply"
    )


@pytest.mark.browser
def test_harness_reads_workspace_and_restores_thread(
    system, tmp_path, monkeypatch, contrast_ratio
):
    from playwright.sync_api import sync_playwright

    pytest.importorskip("aiohttp")
    if executable() is None:
        pytest.skip("Install the Bot extra")
    monkeypatch.setattr(system.backend, "context", 8192)
    receipt = "ev-" + os.urandom(5).hex()
    private = system.studio.bot.root / "workspace"
    private.mkdir(parents=True, mode=0o700)
    (private / "receipt.txt").write_text(receipt)
    execute = system.backend.execute
    budgets = []
    observations = []

    def model(body):
        result = execute(body)
        if not body.get("tools"):
            return result
        names = {tool["function"]["name"] for tool in body["tools"]}
        assert "read" in names and "bash" not in names
        budgets.append(body["max_tokens"])
        seen = [
            m.get("content", "")
            for m in body["messages"]
            if m["role"] == "tool"
        ]
        if seen:
            observations.extend(seen)
            assert receipt in str(seen)
            choice = {"role": "assistant", "content": receipt}
            finish = "stop"
        else:
            choice = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_receipt",
                        "type": "function",
                        "function": {
                            "name": "read",
                            "arguments": json.dumps(
                                {"file_path": "receipt.txt"}
                            ),
                        },
                    }
                ],
            }
            finish = "tool_calls"
        result["choices"] = [
            {"index": 0, "message": choice, "finish_reason": finish}
        ]
        return result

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
            locale="en-US", viewport={"width": 1920, "height": 1000}
        )
        page.set_default_timeout(30000)
        page.goto(system.studio.launch_url())
        assert page.get_by_label("Working folder", exact=True).count() == 0
        agent = page.frame_locator("#bot-client").frame_locator("iframe")
        agent.locator("[contenteditable=true]").first.wait_for()
        assert not agent.get_by_role("dialog").count()
        assert system.store.setting("work_start_folder") == str(private)
        assert (
            agent.locator('[data-slot="sidebar.brand.name"]').inner_text()
            == "EvonBot"
        )
        agent.locator(
            '[data-slot="conversation.hero.brand.mark"] img[alt=""]'
        ).wait_for()
        assert (
            agent.locator("html").evaluate("el => el.ownerDocument.title")
            == "EvonBot"
        )
        editor = agent.locator("[contenteditable=true]").first
        card = agent.locator("[data-composer-card]")
        column = agent.locator("[data-conversation-content]").first
        assert (
            card.bounding_box()["width"]
            >= column.bounding_box()["width"] * 0.92
        )
        agent.get_by_role("button", name="Select model", exact=False).click()
        agent.get_by_role("menuitem", name="Model", exact=False).first.click()
        option = agent.get_by_role(
            "menuitemradio", name="qwen4-35b-a3b", exact=True
        )
        menu = agent.locator(
            "[data-menu-material]:has([role=menuitemradio][aria-checked=true])"
        )
        for tone in ("light", "dark"):
            page.locator("html").evaluate(
                "(n, tone) => n.dataset.tone = tone", tone
            )
            agent.locator(f'html[data-evoninfer-tone="{tone}"]').wait_for()
            assert option.get_attribute("aria-checked") == "true"
            assert contrast_ratio(menu) >= 4.5
            assert contrast_ratio(option) >= 4.5
        option.click()
        page.set_viewport_size({"width": 390, "height": 844})
        assert column.evaluate(
            "n => n.ownerDocument.documentElement.scrollWidth <= innerWidth"
        )
        assert page.locator(".bot-context-name").is_visible()
        page.set_viewport_size({"width": 1440, "height": 900})
        agent.get_by_role("button", name="Make a plan").click()
        assert "concrete steps" in editor.inner_text()
        editor.fill("Read receipt.txt and give me the receipt.")
        agent.locator(".evon-starters button.relevant").wait_for()
        assert not observations
        assert agent.locator("[data-evon-add-folder]").count() == 1
        page.get_by_role("button", name="Server", exact=True).click()
        page.get_by_role(
            "heading", name="Server overview", exact=True
        ).wait_for()
        page.get_by_role("button", name="Work", exact=True).click()
        assert "receipt.txt" in editor.inner_text()
        editor.press("Enter")
        agent.get_by_text(receipt, exact=True).last.wait_for()
        assert observations and len(budgets) >= 2
        editor.fill("请帮忙查看项目文件")
        agent.locator(".evon-starters button.relevant").wait_for()
        editor.fill("Tell me more")
        agent.locator(".evon-starters").wait_for(state="hidden")
        assert (
            agent.locator("html")
            .evaluate("el => el.ownerDocument.title")
            .endswith("EvonBot")
        )
        page.reload()
        agent.get_by_text(receipt, exact=True).last.wait_for()
        page.get_by_role("button", name="Model activity").click()
        page.get_by_label("Record timings for this workspace").uncheck()
        page.locator(".bot-calls").wait_for(state="detached")
        assert system.studio.bot.status()["recording"] is False
        browser.close()


@pytest.mark.skipif(
    sys.platform != "darwin", reason="Native WebKit is available on macOS"
)
def test_webkit_opens_only_the_isolated_agent_frame(system, tmp_path):
    if not shutil.which("xcrun"):
        pytest.skip("Apple Command Line Tools required")
    start_bot(system, tmp_path)
    binary = tmp_path / "bot-frames"
    subprocess.run(
        [
            "xcrun",
            "clang",
            "-fobjc-arc",
            "-mmacosx-version-min=13.0",
            "-framework",
            "AppKit",
            "-framework",
            "WebKit",
            ROOT / "desktop/src-tauri/src/workspace_toolbar.m",
            ROOT / "desktop/tests/bot_frames.m",
            "-o",
            binary,
        ],
        check=True,
        timeout=45,
    )
    subprocess.run(
        [binary],
        input=system.studio.launch_url() + "\n",
        text=True,
        check=True,
        timeout=65,
    )


def test_runtime_exits_when_its_owner_pipe_closes(tmp_path):
    marker = tmp_path / "ready"
    command = [
        sys.executable,
        "-c",
        "import pathlib,sys,time;pathlib.Path(sys.argv[1]).touch();time.sleep(60)",
        str(marker),
    ]
    with subprocess.Popen(
        ["/bin/sh", ROOT / "src/evoninfer/bot-owner.sh", *command],
        stdin=subprocess.PIPE,
        start_new_session=True,
    ) as guard:
        try:
            for _ in range(100):
                if marker.exists():
                    break
                time.sleep(0.02)
            assert marker.exists()
            guard.stdin.close()
            guard.wait(timeout=5)
        finally:
            if guard.poll() is None:
                import signal

                os.killpg(guard.pid, signal.SIGKILL)


def test_branding_is_limited_to_the_shipped_framework_ui():
    from evoninfer.bot_brand import modules

    layout = b"window.__ModuleLoader__.load({id:`@deepseek-ai/dsh-client-ui-layout`,factory:()=>{const title=`DeepSeek Harness`}});"
    custom = b"window.__ModuleLoader__.load({id:`@third/notes`,factory:()=>{const text=`DeepSeek Harness is the upstream project`}});"
    transcript = b'{"role":"user","content":"DeepSeek Harness"}'
    assert (
        modules(layout + b"\n" + custom)
        == layout.replace(b"DeepSeek Harness", b"EvonBot") + b"\n" + custom
    )
    assert modules(transcript) == transcript


def test_local_work_uses_its_socket_when_the_browser_reports_offline():
    from evoninfer import bot_brand

    node = shutil.which("node")
    if not node:
        pytest.skip("This browser module check uses Node.js")
    watch = (
        b"function watchBrowserNetwork(controller){"
        b"controller.setNetworkAvailable(window.navigator.onLine);"
        b"return()=>{}}"
    )
    header = b"window.__ModuleLoader__.load({id:`@deepseek-ai/dsh-client-connection`,"
    module = (
        header + b"factory:()=>{" + watch + b";return watchBrowserNetwork}});"
    )
    unrelated = module.replace(
        b"@deepseek-ai/dsh-client-connection", b"external"
    )
    adapted = bot_brand.modules(module + b"\n" + unrelated)
    assert adapted.endswith(unrelated)
    assert bot_brand.modules(adapted) == adapted
    script = (
        b"""
        let watch;
        globalThis.window = {navigator: {onLine: false}, __ModuleLoader__: {
          load(module) {
            if (module.id === '@deepseek-ai/dsh-client-connection') watch = module.factory();
          }
        }};
    """
        + adapted
        + b"""
        for (const [hostname, expected] of [
          ['localhost', true], ['127.0.0.1', true], ['[::1]', true], ['example.org', false],
        ]) {
          globalThis.location = {hostname};
          let available;
          watch({setNetworkAvailable(value) { available = value; }})();
          if (available !== expected) process.exit(1);
        }
    """
    )
    subprocess.run([node], input=script, check=True)


@pytest.mark.parametrize("disk_backed", [False, True])
def test_work_tools_use_the_ordinary_small_window_preset(tmp_path, disk_backed):
    from types import SimpleNamespace

    from evoninfer import bot, config

    overlay = bot.configure_model(
        SimpleNamespace(port=12345),
        config.MODEL,
        8192,
        4096,
        tmp_path,
        disk_backed=disk_backed,
    )
    title = next(
        change for change in overlay if change.get("id") == "session-title-llm"
    )
    assert title.get("disabled", False) is disk_backed
    default = next(
        change
        for change in overlay
        if change.get("id") == "agent-preset-registry"
    )
    assert default["config"]["default"] == "evon-essentials"
    presets = [
        item["config"]["id"]
        for change in overlay
        for item in change.get("insert", [])
        if item.get("name") == "@deepseek-ai/dsh-agent-preset"
    ]
    assert "evon-essentials" in presets and "evon-browser" not in presets
    instructions = next(
        change for change in overlay if change.get("id") == "system-prompt"
    )
    assert "computer_use" in instructions["config"]["personaSuffix"]


@pytest.mark.parametrize(
    ("request_text", "expected"),
    [
        (
            "Open https://example.org in the browser.",
            {"browser_open", "browser_click", "read"},
        ),
        (
            "访问 https://example.org 并总结",
            {"browser_open", "browser_click", "read"},
        ),
        ("Check macOS Accessibility.", {"computer_use", "read"}),
        (
            "Open https://example.org in my signed-in browser",
            {"computer_use", "read"},
        ),
        ("走浏览器，我已登录 twitter", {"computer_use", "read"}),
    ],
)
def test_work_limits_explicit_automation_to_available_tools(
    request_text, expected
):
    from evoninfer.bot_gateway import focus_work_tools

    payload = dict(
        messages=[
            dict(role="system", content="Original"),
            dict(role="user", content=[dict(type="text", text=request_text)]),
            dict(
                role="user",
                content="<system-reminder>Use bash</system-reminder>",
            ),
            dict(
                role="user",
                content="Time sampled while preparing turn 1, step 1",
            ),
            dict(role="assistant", content=""),
            dict(role="tool", content="Run a script using a subagent."),
        ],
        tools=[
            dict(type="function", function=dict(name=name))
            for name in (
                "subagent",
                "bash",
                "browser_open",
                "browser_click",
                "read",
                "computer_use",
            )
        ],
    )
    focus_work_tools(payload)
    assert {t["function"]["name"] for t in payload["tools"]} == expected
    assert payload["messages"][0]["content"].startswith("Original")
    assert "stop and tell the user" in payload["messages"][0]["content"]


def test_work_keeps_other_tasks_and_disabled_plugins_unchanged():
    from evoninfer.bot_gateway import focus_work_tools

    for request_text, choice in [
        ("Inspect this repository.", "auto"),
        ("Write a script to open https://example.org.", "auto"),
        ("Open https://example.org", "required"),
        ("Check my Mac permissions.", "auto"),
    ]:
        tools = [
            dict(type="function", function=dict(name=n))
            for n in ("browser_open", "bash")
        ]
        messages = [dict(role="user", content=request_text)]
        payload = dict(tools=tools, messages=messages, tool_choice=choice)
        focus_work_tools(payload)
        assert payload["tools"] == tools
        assert payload["messages"] == [dict(role="user", content=request_text)]


@pytest.mark.parametrize(
    ("name", "result"),
    [
        ("browser_open", "Error: The site was not approved."),
        ("computer_use", "Error: SESSION_LOCKED: Unlock the Mac."),
        ("computer_use", "Error: APP_ACCESS_DENIED: Calculator"),
    ],
)
def test_access_refusal_stops_tools_for_the_matching_step_only(name, result):
    from evoninfer.bot_gateway import refused_work_access

    call = {"id": "a", "function": {"name": name}}
    assistant = {"role": "assistant", "tool_calls": [call]}
    reply = {"role": "tool", "tool_call_id": "a", "content": result}
    pair = [assistant, reply]
    assert refused_work_access({"messages": pair})
    assert not refused_work_access(
        {"messages": [*pair, {"role": "user", "content": "Next"}]}
    )
    for other in (
        dict(reply, tool_call_id="b"),
        dict(reply, content="Page URL: https://example.org/\n" + result),
        dict(reply, content="Error: Timeout"),
    ):
        assert not refused_work_access({"messages": [assistant, other]})


@pytest.mark.parametrize("stream", [True, False])
def test_site_decline_is_a_local_answer_without_another_model_call(
    system, stream
):
    from evoninfer.bot_gateway import BotGateway
    from evoninfer.config import MODEL

    gateway = BotGateway(system.studio.connection, MODEL)
    gateway.start()
    try:
        function = dict(
            name="browser_open",
            arguments=json.dumps(
                dict(url="https://news.example.org/private?key=secret")
            ),
        )
        body = dict(
            model=MODEL,
            stream=stream,
            messages=[
                dict(role="user", content="Read today's headlines"),
                dict(
                    role="assistant",
                    tool_calls=[dict(id="turn", function=function)],
                ),
                dict(
                    role="tool",
                    tool_call_id="turn",
                    content=[
                        dict(
                            type="text",
                            text="Error: The site was not approved.",
                        )
                    ],
                ),
                dict(
                    role="user",
                    content="<system-reminder>Current time</system-reminder>",
                ),
            ],
        )
        response = httpx.post(
            f"http://127.0.0.1:{gateway.port}/_model/v1/chat/completions",
            headers={"Authorization": "Bearer " + gateway.model_token},
            json=body,
        )
        assert response.status_code == 200
        assert not system.backend.entered.is_set()
        assert "private" not in response.text and "secret" not in response.text
        assert "tool_call" not in response.text
        if stream:
            events = response.text.strip().split("\n\n")
            assert events[-1] == "data: [DONE]"
            chunks = [
                json.loads(line.removeprefix("data: "))["choices"][0]
                for line in events[:-1]
            ]
            assert chunks[-1]["finish_reason"] == "stop"
            reply = chunks[0]["delta"]
        else:
            reply = response.json()["choices"][0]["message"]
        assert reply["role"] == "assistant"
        assert (
            "Website access declined for https://news.example.org."
            in reply["content"]
        )
        assert "Work permissions" in reply["content"]
    finally:
        gateway.close()


def test_browser_repeated_reads_require_identical_consecutive_observations():
    from evoninfer.bot_gateway import repeated_browser_read

    def step(call_id, name, observation):
        return [
            {
                "role": "assistant",
                "tool_calls": [{"id": call_id, "function": {"name": name}}],
            },
            {"role": "tool", "tool_call_id": call_id, "content": observation},
        ]

    first = step("a", "browser_read", "Ready")
    assert repeated_browser_read(
        {"messages": first + step("b", "browser_read", "Ready")}
    )
    for following in (
        step("b", "browser_click", "Ready"),
        step("b", "browser_read", "Running"),
        [{"role": "user", "content": "Check again"}],
    ):
        assert not repeated_browser_read({"messages": first + following})
    mismatched = step("b", "browser_read", "Ready")
    mismatched[-1]["tool_call_id"] = "other"
    assert not repeated_browser_read({"messages": first + mismatched})


def test_native_browser_checks_the_installed_arm64_minimum(
    tmp_path, monkeypatch
):
    from evoninfer import bot

    runtime = tmp_path / "evonbot"
    plugin = tmp_path / "node/node_modules/@evoninfer/work-browser"
    monkeypatch.setattr(bot.sys, "platform", "darwin")
    monkeypatch.setattr(bot.platform, "machine", lambda: "arm64")
    (plugin / "bin").mkdir(parents=True)
    (plugin / "bin/lightpanda").touch()
    for version, available in (
        ("15.8.2", False),
        ("15.8.3", True),
        ("26.6.2", True),
        ("", False),
    ):
        monkeypatch.setattr(
            bot.platform,
            "mac_ver",
            lambda version=version: (version, None, None),
        )
        assert bool(bot.browser_plugin(runtime)) == available
