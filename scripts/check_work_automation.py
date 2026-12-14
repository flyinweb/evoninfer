"""Qualify the installed Work plugins against a private form and macOS permissions."""

import json
import plistlib
import secrets
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from bundle_work_plugins import signed_helper
from playwright.sync_api import expect


@contextmanager
def local_form():
    """Issue a receipt only after the browser submits the requested field value."""
    marker = "EV-" + secrets.token_hex(4).upper()
    submissions = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            size = int(self.headers.get("Content-Length", "0"))
            if (
                self.path != "/verify"
                or size != len(b"code=GREEN")
                or self.rfile.read(size) != b"code=GREEN"
            ):
                self.send_error(400)
                return
            submissions.append(self.path)
            self.send_response(303)
            self.send_header("Location", "/receipt")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            if self.path == "/receipt" and submissions:
                body = f"<h1>Verification receipt {marker}</h1>"
            elif self.path == "/":
                body = (
                    '<title>Local form</title><form method="post" action="/verify">'
                    '<label>Code <input name="code"></label>'
                    "<button>Show receipt</button></form>"
                )
            else:
                self.send_error(404)
                return
            content = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as site:
        thread = threading.Thread(target=site.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{site.server_port}", marker, submissions
        finally:
            site.shutdown()
            thread.join()


def browser_dialog(agent, *, ordinary=True, timeout_s=120):
    """Ask local Qwen to submit a form, review the exact origin and grade its reply."""
    chooser = agent.get_by_title("Choose the agent preset for your new task")
    if not ordinary:
        chooser.click()
        agent.get_by_text("Browser", exact=True).last.click()
    preset = "Workspace essentials" if ordinary else "Browser"
    expect(chooser).to_have_text(preset)
    with local_form() as (url, marker, submissions):
        editor = agent.locator("[contenteditable=true]").first
        editor.fill(
            f"Open {url}/ in the browser. Enter GREEN in the Code field, click "
            "Show receipt once and tell me the verification receipt."
        )
        editor.press("Enter")
        # Consent is valid only for this run's disposable loopback origin.
        expect(
            agent.get_by_text("on " + url + "?", exact=False).last
        ).to_be_visible(timeout=timeout_s * 1000)
        agent.get_by_role("button", name="Allow once", exact=True).click()
        agent.locator('[data-turn-tail="1"][data-actions-reveal]').wait_for(
            timeout=timeout_s * 1000
        )
        replies = agent.locator(
            '[data-chat-turn="1"][data-chat-flow-kind="assistant-step"]'
        ).all_inner_texts()
        answer = " ".join(replies)
        if marker not in answer or len(submissions) != 1:
            raise ValueError(
                f"The local form received {len(submissions)} valid submissions. "
                f"Expected one and receipt {marker}. Work replied: {answer[-600:]}"
            )
        return {
            "preset": preset,
            "origin_approved": True,
            "form_submissions": 1,
            "receipt_verified": True,
        }


def native_dialog(agent, home, harness, *, timeout_s=150):
    """Prove that a normal conversation actually used the signed helper."""
    agent.get_by_text("New Session", exact=True).first.click()
    chooser = agent.get_by_title("Choose the agent preset for your new task")
    expect(chooser).to_have_text("Workspace essentials")
    editor = agent.locator("[contenteditable=true]").first
    editor.fill(
        "Use the computer tool to check whether macOS Accessibility is enabled. "
        "Report the permission state. Do not open an application or request permission."
    )
    editor.press("Enter")
    agent.locator('[data-turn-tail="1"][data-actions-reveal]').wait_for(
        timeout=timeout_s * 1000
    )
    for ledger in home.rglob("session.v4.jsonl.zstd"):
        raw = subprocess.check_output(
            [
                harness / "bin/node",
                "-e",
                "process.stdout.write(require('node:zlib').zstdDecompressSync(require('node:fs').readFileSync(process.argv[1])))",
                ledger,
            ],
            timeout=10,
        )
        for line in raw.splitlines():
            event = json.loads(line)
            call = event.get("data", {})
            if (
                event.get("type") == "tool/call"
                and call.get("name") == "computer_use"
                and json.loads(call["arguments"]).get("method")
                == "getCapabilities"
            ):
                return "getCapabilities"
    raise ValueError(
        "The default conversation did not call the macOS permissions helper."
    )


def native_panel(agent, *, ordinary=True):
    """Inspect native permissions and verify the installed plugin's default."""
    agent.get_by_role("button", name="Plugins", exact=True).click()
    if not ordinary:
        group = agent.get_by_text("Experimental plugins", exact=True).locator(
            ".."
        )
        group.get_by_role("button", name="More", exact=True).click()
    toggle = agent.get_by_role("switch", name="Enable Computer use", exact=True)
    if ordinary:
        expect(toggle).to_be_checked()
    else:
        expect(toggle).not_to_be_checked()
        toggle.click()
    agent.get_by_role("button", name="View Computer use", exact=True).click()
    expect(agent.get_by_text("3 total · 3 running", exact=True)).to_be_visible(
        timeout=45000
    )
    permissions = agent.locator("[data-cua-settings]")
    expect(permissions).to_have_attribute("aria-busy", "false", timeout=45_000)
    recording = permissions.get_by_text("Screen Recording", exact=True)
    expect(recording).to_be_visible()
    recording.evaluate(
        "el => el.scrollIntoView({block: 'center', behavior: 'instant'})"
    )
    expect(recording).to_be_in_viewport(ratio=1)
    expect(agent.get_by_text("Accessibility", exact=True)).to_be_in_viewport(
        ratio=1
    )


def native_permissions(harness):
    """Query the upstream signed helper without requesting or changing OS access."""
    helper = signed_helper(harness / "node/node_modules")
    info = plistlib.loads((helper / "Contents/Info.plist").read_bytes())
    binary = helper / "Contents/MacOS" / info["CFBundleExecutable"]
    methods = ("getCapabilities", "permissionStatus")
    payload = "".join(
        json.dumps({"id": method, "method": method, "params": {}}) + "\n"
        for method in methods
    )
    probe = subprocess.run(
        [binary],
        input=payload,
        capture_output=True,
        text=True,
        check=True,
        timeout=45,
    )
    replies = {
        item["id"]: item["result"]
        for item in map(json.loads, probe.stdout.splitlines())
    }
    status = replies["permissionStatus"]
    if status["platform"] != "darwin" or any(
        type(status.get(k)) is not bool
        or status[k] != replies["getCapabilities"]["permissions"][k]
        for k in ("accessibility", "screenRecording")
    ):
        raise ValueError(
            "Native helper returned inconsistent permission status"
        )
    return {
        "identifier": info["CFBundleIdentifier"],
        "original_signature_verified": True,
        "accessibility_granted": status["accessibility"],
        "screen_recording_granted": status["screenRecording"],
    }
