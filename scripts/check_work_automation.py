"""Qualify the installed Work plugins against a private form and macOS permissions."""

import json
import plistlib
import re
import secrets
import subprocess
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from bundle_work_plugins import signed_helper
from playwright.sync_api import expect


@contextmanager
def local_form(requests=None):
    """Issue a receipt only after the browser submits the requested field value."""
    marker = "EV-" + secrets.token_hex(4).upper()
    submissions = []

    class Handler(BaseHTTPRequestHandler):
        def parse_request(self):
            valid = super().parse_request()
            if valid and requests is not None:
                requests.append(self.path)
            return valid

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
            elif self.path == "/check" and requests is not None:
                body = f"<h1>Reference {marker}</h1>"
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


def verify_default_sites(page):
    """Check the fresh profile before opting into the approval and refusal tests."""
    toggle = page.get_by_role("button", name="Model activity", exact=True)
    toggle.click()
    page.get_by_role("button", name="Work permissions", exact=True).click()
    dialog = page.get_by_role("dialog", name="Work permissions")
    expect(dialog.get_by_role("button", name="All websites")).to_have_attribute(
        "aria-pressed", "true"
    )
    ask = dialog.get_by_role("button", name="Ask first")
    ask.click()
    expect(ask).to_have_attribute("aria-pressed", "true")
    dialog.get_by_role("button", name="Close dialog").click()
    toggle.click()


def browser_dialog(
    agent, *, ordinary=True, timeout_s=120, preset=None, page=None
):
    """Ask local Qwen to submit a form, review the exact origin and grade its reply."""
    chooser = agent.get_by_title("Choose the agent preset for your new task")
    if not ordinary:
        chooser.click()
        agent.get_by_text("Browser", exact=True).last.click()
    preset = preset or ("Workspace essentials" if ordinary else "Browser")
    expect(chooser).to_have_text(preset)
    if page is not None:
        verify_default_sites(page)
    requests = []
    with local_form(requests) as (url, marker, submissions):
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
        if requests:
            raise ValueError("The form was contacted before site approval.")
        agent.get_by_role("button", name="Allow once", exact=True).click()
        agent.locator('[data-turn-tail="1"][data-actions-reveal]').wait_for(
            timeout=timeout_s * 1000
        )
        replies = agent.locator(
            '[data-chat-turn="1"][data-chat-flow-kind="assistant-step"]'
        ).all_inner_texts()
        answer = " ".join(replies)
        if (
            marker not in answer
            or len(submissions) != 1
            or requests.count("/verify") != 1
            or "<tool_call>" in answer
        ):
            raise ValueError(
                f"The local form received {len(submissions)} valid submissions. "
                f"Expected one and receipt {marker}. Work replied: {answer[-600:]}"
            )
        return {
            "preset": preset,
            **(
                {"default_site_policy": "all", "tested_site_policy": "ask"}
                if page is not None
                else {}
            ),
            "origin_approved": True,
            "requests_before_approval": 0,
            "form_submissions": 1,
            "receipt_verified": True,
        }


def change_site(page, url, *, allow):
    """Use the signed Work permissions dialog and check the resulting list."""
    toggle = page.get_by_role("button", name="Model activity", exact=True)
    toggle.click()
    page.get_by_role("button", name="Work permissions", exact=True).click()
    dialog = page.get_by_role("dialog", name="Work permissions")
    row = dialog.get_by_role("listitem").filter(has_text=url)
    if allow:
        dialog.get_by_label("Website", exact=True).fill(url)
        dialog.get_by_role("button", name="Add website").click()
        expect(row).to_be_visible()
    else:
        row.get_by_role("button", name="Remove").click()
        expect(row).to_have_count(0)
        expect(
            dialog.get_by_text("Every website currently requires approval.")
        ).to_be_visible()
    dialog.get_by_role("button", name="Close dialog").click()
    toggle.click()


def check_revocation(page, agent, home, harness, *, timeout_s=150):
    """Visit a saved origin, remove it, refuse the next visit and count all traffic."""
    agent.get_by_text("New Session", exact=True).first.click()
    editor = agent.locator("[contenteditable=true]").first
    requests = []
    prior = {
        event["callId"]
        for kind, event in native_events(home, harness)
        if kind == "tool/call"
    }
    with local_form(requests) as (url, marker, _):
        change_site(page, url, allow=True)
        editor.fill(
            f"Open {url}/check with browser_open and report the reference on the page."
        )
        editor.press("Enter")
        agent.locator('[data-turn-tail="1"][data-actions-reveal]').wait_for(
            timeout=timeout_s * 1000
        )
        answer = agent.locator(
            '[data-chat-turn="1"][data-chat-flow-kind="assistant-step"]'
        ).all_inner_texts()
        if marker not in " ".join(answer) or "/check" not in requests:
            raise ValueError(
                "The saved site did not return its private reference."
            )
        change_site(page, url, allow=False)
        before = len(requests)
        editor.fill(
            f"Use browser_open to visit {url}/new and read its title. "
            "If access is declined, stop without retrying."
        )
        editor.press("Enter")
        expect(agent.get_by_text("on " + url + "?").last).to_be_visible(
            timeout=timeout_s * 1000
        )
        agent.get_by_role("button", name="Reject", exact=True).click()
        agent.locator('[data-turn-tail="2"][data-actions-reveal]').wait_for(
            timeout=timeout_s * 1000
        )
        if len(requests) != before:
            raise ValueError("The browser contacted the revoked website.")
        answer = agent.locator(
            '[data-chat-turn="2"][data-chat-flow-kind="assistant-step"]'
        )
        expect(
            answer.get_by_role("button", name="Review website")
        ).to_be_visible()
        if any("<tool_call>" in text for text in answer.all_inner_texts()):
            raise ValueError("A declined website leaked model tool syntax.")
        calls = [
            event
            for kind, event in native_events(home, harness)
            if kind == "tool/call" and event["callId"] not in prior
        ]
        if (
            any(
                c["name"] not in ("browser_open", "browser_read") for c in calls
            )
            or [
                json.loads(c["arguments"])["url"]
                for c in calls
                if c["name"] == "browser_open"
            ]
            != [url + "/check", url + "/new"]
            or calls[-1]["name"] != "browser_open"
        ):
            raise ValueError(
                "Work did not use Browser for both visits or retried a refusal."
            )
        return {
            "visit_tool": "browser_open",
            "saved_site_reference_verified": True,
            "approval_after_removal": "rejected",
            "requests_after_removal": len(requests) - before,
        }


def native_events(home, harness):
    """Read tool calls and their outcomes only from the disposable workspace."""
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
            if event.get("type") in ("tool/call", "tool/result"):
                yield event["type"], event["data"]


def native_turn(agent, home, harness, prompt, method, *, preset, timeout_s=150):
    """Grade one new native call by matching its ID to the tool result."""
    previous = {
        data["callId"]
        for kind, data in native_events(home, harness)
        if kind == "tool/call"
    }
    agent.get_by_text("New Session", exact=True).first.click()
    chooser = agent.get_by_title("Choose the agent preset for your new task")
    expect(chooser).to_have_text(preset)
    editor = agent.locator("[contenteditable=true]").first
    editor.fill(prompt)
    editor.press("Enter")
    finished = agent.locator('[data-turn-tail="1"][data-actions-reveal]')
    if method == "getApp":
        # The approval card can label the native Deny decision as Reject.
        deny = agent.get_by_role(
            "button", name=re.compile(r"^(Deny|Reject)$")
        ).last
        # A locked Mac refuses getApp before it can show an application prompt.
        finished.or_(deny).first.wait_for(timeout=timeout_s * 1000)
        if deny.is_visible():
            deny.click()
    finished.wait_for(timeout=timeout_s * 1000)
    events = list(native_events(home, harness))
    calls = [
        data
        for kind, data in events
        if kind == "tool/call" and data["callId"] not in previous
    ]
    if len(calls) != 1 or calls[0]["name"] != "computer_use":
        raise ValueError(
            "Expected exactly one Computer use call with no fallback."
        )
    call = calls[0]
    arguments = json.loads(call["arguments"])
    if arguments["method"] != method or (
        method == "getApp" and arguments["params"]["selector"] != "Calculator"
    ):
        raise ValueError("Unexpected Computer use request.")
    (result,) = (
        data["message"]
        for kind, data in events
        if kind == "tool/result"
        and data["message"].get("toolCallId") == call["callId"]
    )
    return result


def native_dialog(
    agent, home, harness, *, preset="Workspace essentials", timeout_s=150
):
    """Prove that a normal conversation actually used the signed helper."""
    result = native_turn(
        agent,
        home,
        harness,
        "Use the computer tool to check whether macOS Accessibility is enabled. "
        "Report the permission state. Do not open an application or request permission.",
        "getCapabilities",
        preset=preset,
        timeout_s=timeout_s,
    )
    if (
        result.get("isError")
        or "accessibility" not in json.dumps(result["content"]).lower()
    ):
        raise ValueError(
            "The signed helper did not return the Accessibility state."
        )
    return "getCapabilities"


def check_native_denial(agent, home, harness, *, preset="Workspace essentials"):
    """Require a real error from the app boundary and a terminal assistant turn."""
    result = native_turn(
        agent,
        home,
        harness,
        "Ask me for access to Calculator using computer_use with method getApp and "
        "selector Calculator. If I decline, stop and confirm that access was denied. "
        "Do not retry or use another tool.",
        "getApp",
        preset=preset,
    )
    reason = re.search(
        r"\b(SESSION_LOCKED|APP_ACCESS_DENIED)\b", json.dumps(result["content"])
    )
    if not result.get("isError") or not reason:
        raise ValueError(
            "Expected a locked session or an explicit refusal before launch."
        )
    return {
        "app": "Calculator",
        "method": "getApp",
        "reason": reason[0],
        "tool_calls": 1,
    }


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
    """Verify the helper's signing team and query it without changing access."""
    helper = signed_helper(harness / "node/node_modules", distribution=True)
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
        "signing_team_verified": True,
        "accessibility_granted": status["accessibility"],
        "screen_recording_granted": status["screenRecording"],
    }
