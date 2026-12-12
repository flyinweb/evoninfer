"""Socket-level fixtures for the public API and authenticated Studio."""

import json
import secrets
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from evoninfer.api import create_server
from evoninfer.config import MODEL
from evoninfer.store import Store
from evoninfer.studio import StudioServer


def wait_for_usage(read, ready):
    """Wait for accounting committed after an HTTP response has been delivered."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        value = read()
        if ready(value):
            return value
        time.sleep(0.02)
    raise AssertionError("Usage did not reach its expected state")


@pytest.fixture
def contrast_ratio():
    """Read the WCAG contrast of opaque text against its painted surface."""
    return lambda locator: locator.evaluate(r"""element => {
        const channels = css => css.match(/[\d.]+/g).map(Number);
        function luminance(rgb) {
          const [r, g, b] = rgb.map(channel => {
            const v = channel / 255;
            return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
          });
          return 0.2126 * r + 0.7152 * g + 0.0722 * b;
        }
        const fg = luminance(channels(getComputedStyle(element).color));
        for (let e = element; e; e = e.parentElement) {
          const rgba = channels(getComputedStyle(e).backgroundColor);
          if (rgba.length === 4 && rgba[3] === 0) continue;
          if (rgba.length === 4 && rgba[3] !== 1) throw Error("Translucent test surface");
          const bg = luminance(rgba);
          return (Math.max(fg, bg) + 0.05) / (Math.min(fg, bg) + 0.05);
        }
        throw Error("Missing painted surface");
    }""")


class ContractBackend:
    """Deterministic engine double for transport, grading and isolation tests."""

    context = 16384
    worker_starts = 1
    failures = 0

    def __init__(self):
        self.gate = threading.BoundedSemaphore(1)
        self.entered = threading.Event()
        self.resume = threading.Event()
        self.resume.set()

    def prepare(self, body):
        return body

    def execute(self, body):
        self.entered.set()
        if not self.resume.wait(5):
            raise TimeoutError()
        history = body["messages"]
        prompt = history[-1]["content"]
        if prompt == "Simulate backend failure":
            raise RuntimeError("sensitive diagnostic")
        msg = {"role": "assistant", "content": "42"}
        reason = "stop"
        if history[-1]["role"] == "tool":
            msg["content"] = prompt
        elif body.get("tools"):
            name = body["tools"][0]["function"]["name"]
            args = {"ticket": "Q-104"} if name == "read_ci_run" else {}
            msg.update(
                content=None,
                tool_calls=[
                    {
                        "type": "function",
                        "id": "call_fixture",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(args),
                        },
                    }
                ],
            )
            reason = "tool_calls"
        elif "####" in prompt:
            msg["content"] = "#### 42"
        return dict(
            id="chatcmpl-fixture",
            created=int(time.time()),
            object="chat.completion",
            model=MODEL,
            choices=[dict(index=0, message=msg, finish_reason=reason)],
            usage=dict(prompt_tokens=12, completion_tokens=2, total_tokens=14),
            nanoattention=dict(
                decode_seconds=0.1,
                prefill_seconds=0.01,
                metal_allocated_bytes=1234,
                resident_slots=1,
                unexpected_secret="excluded",
            ),
        )

    def abort(self):
        self.resume.set()


@contextmanager
def running(server):
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.03}, daemon=True
    )
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.fixture
def system(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOAGENT_HOME", str(tmp_path / "state"))
    key = secrets.token_urlsafe(32)
    monkeypatch.setenv("NANOATTENTION_API_KEY", key)
    backend = ContractBackend()
    store = Store()
    with running(create_server(0, backend, key, store)) as api:
        url = f"http://127.0.0.1:{api.server_port}/v1"
        with running(StudioServer(0, url)) as studio:
            yield SimpleNamespace(
                api=api,
                backend=backend,
                store=store,
                url=url,
                key=key,
                studio=studio,
                base=f"http://127.0.0.1:{studio.server_port}",
            )
