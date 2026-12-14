"""Qualify the optional Work presets against a private form and macOS permissions."""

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
        def do_GET(self):
            if self.path == "/verify?code=GREEN":
                submissions.append(self.path)
                body = f"<h1>Verification receipt {marker}</h1>"
            else:
                body = (
                    '<title>Local form</title><form action="/verify">'
                    '<label>Code <input name="code"></label>'
                    "<button>Show receipt</button></form>"
                )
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


def browser_dialog(agent):
    """Ask local Qwen to submit a form, review the exact origin and grade its reply."""
    chooser = agent.get_by_title("Choose the agent preset for your new task")
    chooser.click()
    agent.get_by_text("Browser", exact=True).last.click()
    expect(chooser).to_have_text("Browser")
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
        ).to_be_visible(timeout=90000)
        agent.get_by_role("button", name="Allow once", exact=True).click()
        agent.locator('[data-turn-tail="1"][data-actions-reveal]').wait_for(
            timeout=120000
        )
        replies = agent.locator(
            '[data-chat-turn="1"][data-chat-flow-kind="assistant-step"]'
        ).all_inner_texts()
        if marker not in " ".join(replies) or len(submissions) != 1:
            raise ValueError(
                "Work must return the receipt after exactly one submission"
            )
        return {
            "preset": "Browser",
            "origin_approved": True,
            "form_submissions": 1,
            "receipt_verified": True,
        }


def native_panel(agent):
    """Open the real opt-in plugin and verify that its permission controls mount."""
    agent.get_by_role("button", name="Plugins", exact=True).click()
    group = agent.get_by_text("Experimental plugins", exact=True).locator("..")
    group.get_by_role("button", name="More", exact=True).click()
    toggle = agent.get_by_role("switch", name="Enable Computer use", exact=True)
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
