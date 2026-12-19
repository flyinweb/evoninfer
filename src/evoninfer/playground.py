"""Relay the two supported OpenAI generation routes to an authenticated Studio."""

import contextlib
import http.client
import json
import re
import urllib.error

from evoninfer.http import RequestError

ROUTES = {
    "/api/playground/chat/completions": "/v1/chat/completions",
    "/api/playground/responses": "/v1/responses",
}
MAX_RESPONSE = 8 * 1024 * 1024


def _valid_turn(turn):
    if not isinstance(turn, dict) or set(turn) - {
        "seq",
        "input",
        "prompt",
        "text",
        "calls",
        "state",
        "error",
        "committed",
        "usage",
        "finish",
        "elapsed",
    }:
        return False
    message = turn.get("input")
    calls = turn.get("calls")
    return (
        type(turn.get("seq")) is int
        and turn["seq"] > 0
        and isinstance(turn.get("text"), str)
        and type(turn.get("committed")) is bool
        and turn.get("state")
        in ("Complete", "Length limit", "Failed", "Stopped", "Interrupted")
        and (
            message is None
            or (
                isinstance(message, dict)
                and message.get("role") in ("user", "tool")
                and isinstance(message.get("content"), str)
                and not set(message)
                - {"role", "content", "name", "tool_call_id"}
            )
        )
        and isinstance(calls, list)
        and all(
            isinstance(c, dict)
            and isinstance(c.get("id"), str)
            and isinstance(c.get("function"), dict)
            and all(
                isinstance(c["function"].get(k), str)
                for k in ("name", "arguments")
            )
            for c in calls
        )
    )


def session(handler, store, endpoint, method):
    """Keep the current local conversation per endpoint across client launches."""
    key = "playground:" + endpoint
    if method == "GET":
        return dict(
            endpoint=endpoint,
            **store.setting(key, {"revision": 0, "session": None}),
        )
    if method != "PUT":
        raise RequestError("Unsupported conversation operation", 405)
    body = handler.body(MAX_RESPONSE)
    if body.get("endpoint") != endpoint:
        raise RequestError("The selected inference endpoint changed", 409)
    data = body.get("session")
    if (
        type(body.get("revision")) is not int
        or not isinstance(data, dict)
        or not isinstance(data.get("user"), str)
        or not re.fullmatch(r"studio-[0-9a-f-]{36}", data["user"])
        or not isinstance(data.get("turns"), list)
        or any(not _valid_turn(t) for t in data["turns"])
        or not isinstance(data.get("options"), dict)
        or not isinstance(data["options"].get("outputSchema", ""), str)
        or set(data) != {"user", "turns", "options"}
        or set(data["options"])
        - {
            "endpoint",
            "system",
            "model",
            "limit",
            "effort",
            "stream",
            "trace",
            "format",
            "outputSchema",
            "agent",
        }
    ):
        raise RequestError("Invalid Playground conversation")
    with store.connection() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT value FROM settings WHERE key=?", (key,)
        ).fetchone()
        revision = json.loads(row[0])["revision"] if row else 0
        if body["revision"] != revision:
            raise RequestError(
                "This conversation changed in another window. Reload to continue.",
                409,
            )
        db.execute(
            "INSERT OR REPLACE INTO settings(key,value) VALUES (?,?)",
            (key, json.dumps(dict(revision=revision + 1, session=data))),
        )
    return {"revision": revision + 1}


def generate(handler, connection, route):
    """Preserve upstream status, request identity and SSE frame delivery."""
    body = handler.body()
    trace = handler.headers.get("X-Evoninfer-Trace")
    if trace not in (None, "on", "off"):
        raise RequestError("Per-request tracing expects on or off")
    try:
        response = connection.open(
            route,
            "POST",
            body,
            timeout=900,
            trace=trace,
            expected=handler.headers.get("X-Evoninfer-Endpoint"),
        )
    except urllib.error.HTTPError as exc:
        if not 400 <= exc.code < 600:
            exc.close()
            raise RequestError(
                "The inference endpoint redirected the request", 502
            ) from None
        response = exc
    except BlockingIOError:
        raise
    except OSError as exc:
        raise ConnectionError("Inference server is unreachable") from exc
    with response:
        content_type = response.headers.get_content_type()
        headers = {}
        request_id = response.headers.get("X-Request-ID", "")
        if re.fullmatch(r"[a-zA-Z0-9_.:-]{1,160}", request_id):
            headers["X-Request-ID"] = request_id
        recorded = response.headers.get(
            "X-Evoninfer-Trace", response.headers.get("X-Nano-Trace")
        )
        if recorded in ("on", "off"):
            headers["X-Evoninfer-Trace"] = recorded
        if content_type == "text/event-stream" and response.status == 200:
            _relay_stream(handler, response, headers)
            return
        if content_type != "application/json":
            raise RequestError(
                "Expected an OpenAI JSON response or event stream", 502
            )
        data = response.read(MAX_RESPONSE + 1)
        if len(data) > MAX_RESPONSE:
            raise RequestError(
                "Inference reply exceeds the Studio response limit", 502
            )
        handler.send_bytes(
            response.status, data, "application/json; charset=utf-8", headers
        )


def _relay_stream(handler, response, headers):
    handler.send_response(200)
    for key, value in {
        **headers,
        "Content-Type": "text/event-stream",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        "Connection": "close",
    }.items():
        handler.send_header(key, value)
    handler.end_headers()
    handler.close_connection = True
    size = 0
    try:
        while chunk := response.read1(64 * 1024):
            size += len(chunk)
            if size > MAX_RESPONSE:
                raise ValueError(
                    "Inference reply exceeds the Studio response limit"
                )
            handler.wfile.write(chunk)
            handler.wfile.flush()
    except (OSError, http.client.HTTPException, ValueError) as exc:
        message = (
            str(exc)
            if isinstance(exc, ValueError)
            else "Inference connection interrupted"
        )
        with contextlib.suppress(OSError):
            event = json.dumps({"error": {"message": message}})
            handler.wfile.write(
                ("\n\nevent: error\ndata: " + event + "\n\n").encode()
            )
            handler.wfile.flush()
