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
