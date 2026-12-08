"""Authenticated OpenAI-compatible loopback API and request instrumentation."""

import contextlib
import json
import logging
import queue
import threading

from nanoagent import config, responses, telemetry
from nanoagent.http import Handler, LoopbackServer, RequestError
from nanoagent.vendor import codegraff_adapter, qwen4_adapter


def _model(model, context):
    return dict(
        id=model,
        object="model",
        created=0,
        owned_by="nanoattention",
        context_length=context,
    )


def _normalize(payload):
    if "messages" in payload and isinstance(payload["messages"], list):
        for item in payload["messages"]:
            if not isinstance(item, dict):
                raise RequestError("Messages must be objects")
            if item.get("role") == "developer":
                item["role"] = "system"
    if "user" in payload and (
        not isinstance(payload["user"], str) or len(payload["user"]) > 256
    ):
        raise RequestError("user must be a string of at most 256 characters")
    if "nanoattention_options" in payload and not isinstance(
        payload["nanoattention_options"], dict
    ):
        raise RequestError("nanoattention_options must be an object")
    # Validate public options before allocating/evicting a conversation slot.
    qwen4_adapter.validate_qwen4_options(payload, 2**31 - 1)


class ApiHandler(Handler):
    """Own one measurement and one admission permit for the full request."""

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_PUT(self):
        self._handle("PUT")

    def do_DELETE(self):
        self._handle("DELETE")

    def _handle(self, method):
        route = self.route
        known = (
            route
            in {
                "/health",
                "/v1/models",
                "/v1/chat/completions",
                "/v1/responses",
            }
            or route.startswith("/v1/models/")
            and route[11:] in qwen4_adapter.MODEL_ALIASES
        )
        m = telemetry.Measurement(route if known else "unknown")
        status = 500
        authorized = False
        headers = {"X-Request-ID": m.data["id"]}
        try:
            self.guard_host()
            if method == "GET" and route == "/health":
                self.json(
                    200,
                    dict(
                        status="ok",
                        model=config.MODEL,
                        context_length=self.server.backend.context,
                    ),
                    headers,
                )
                return
            if not self.bearer(self.server.api_key):
                raise RequestError(
                    "Invalid bearer credential", 401, "invalid_api_key"
                )
            authorized = True
            if route.startswith("/nano/"):
                authorized = False  # Control-plane polling must not populate request traces.
                from nanoagent.connection import server_snapshot

                store = self.server.store
                if method == "GET" and route == "/nano/diagnostics":
                    result = server_snapshot(store, self.server.backend)
                elif route == "/nano/traces" and method == "GET":
                    result = {"items": store.rows("traces", 100)}
                elif route == "/nano/traces" and method == "DELETE":
                    store.clear_traces()
                    result = {"cleared": True}
                elif method == "GET" and route.startswith("/nano/traces/"):
                    try:
                        result = store.get("traces", route.split("/")[-1])
                    except KeyError:
                        raise RequestError(
                            "Trace not found", 404, "not_found"
                        ) from None
                elif route == "/nano/tracing" and method == "PUT":
                    enabled = self.body(1024).get("enabled")
                    if type(enabled) is not bool:
                        raise RequestError("enabled must be a boolean")
                    store.set("tracing", enabled)
                    result = {"enabled": enabled}
                else:
                    raise RequestError(
                        "Unknown diagnostics endpoint", 404, "not_found"
                    )
                self.json(200, result, headers)
                return
            trace = self.headers.get("X-Nano-Trace")
            if trace not in (None, "on", "off"):
                raise RequestError("X-Nano-Trace expects on or off")
            m.enabled = (
                self.server.store.setting("tracing")
                if trace is None
                else trace == "on"
            )
            headers["X-Nano-Trace"] = "on" if m.enabled else "off"
            if method == "GET" and route == "/v1/models":
                self.json(
                    200,
                    dict(
                        object="list",
                        data=[
                            _model(config.MODEL, self.server.backend.context)
                        ],
                    ),
                    headers,
                )
            elif (
                method == "GET"
                and route.startswith("/v1/models/")
                and route[11:] in qwen4_adapter.MODEL_ALIASES
            ):
                self.json(
                    200,
                    _model(route[11:], self.server.backend.context),
                    headers,
                )
            elif method == "POST" and route in (
                "/v1/chat/completions",
                "/v1/responses",
            ):
                self._completion(route, m, headers)
            else:
                raise RequestError(
                    "Endpoint or model not found", 404, "not_found"
                )
            status = 200
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            status = 499
            m.data["error"] = "client_disconnected"
        except Exception as exc:
            status = getattr(exc, "status", 502)
            m.data["error"] = getattr(
                exc,
                "code",
                "invalid_request" if status < 500 else "inference_error",
            )
            if getattr(self, "stream_started", False):
                self.close_connection = True
                with contextlib.suppress(OSError):
                    self.wfile.write(
                        b'event: error\ndata: {"error":{"message":"Inference interrupted","type":"server_error"}}\n\ndata: [DONE]\n\n'
                    )
            else:
                with contextlib.suppress(OSError):
                    self.error_json(
                        exc
                        if hasattr(exc, "status")
                        else RequestError(
                            "Backend failed", 502, "inference_error"
                        ),
                        headers,
                    )
        finally:
            if authorized:
                try:
                    m.finish(self.server.store, status)
                except Exception:
                    logging.getLogger(__name__).warning(
                        "Performance sample could not be stored"
                    )
            self.close_connection = True

    def _completion(self, route, m, headers):
        body = self.body()
        if route == "/v1/responses":
            for name in ("text", "reasoning"):
                if body.get(name) is not None and not isinstance(
                    body[name], dict
                ):
                    raise RequestError(f"{name} must be an object")
            payload = responses.chat_payload(body)
        else:
            payload = body
        _normalize(payload)
        backend = self.server.backend
        m.data.update(
            stream=bool(payload.get("stream")),
            tool_count=len(payload.get("tools") or []),
        )
        start = m.ms()
        acquired = (
            backend.gate.acquire_for(payload)
            if hasattr(backend.gate, "acquire_for")
            else backend.gate.acquire(blocking=False)
        )
        m.data["queue_ms"] = round(m.ms() - start, 3)
        if not acquired:
            raise RequestError(
                "Local inference queue is full", 429, "queue_full"
            )
        try:
            tick = m.ms()
            plan = backend.prepare(payload)
            m.data["prepare_ms"] = round(m.ms() - tick, 3)
            if payload.get("stream"):
                self._stream(backend, plan, route, payload, body, m, headers)
            else:
                result = backend.execute(plan)
                m.attach(result)
                output = (
                    responses.response(result, body)
                    if route == "/v1/responses"
                    else dict(result)
                )
                if not m.enabled:
                    output.pop("nanoattention", None)
                self.json(200, output, headers)
                m.data["delivery_ms"] = m.ms()
        finally:
            backend.gate.release()

    def _stream(self, backend, plan, route, payload, body, m, headers):
        self.send_response(200)
        for k, v in {
            **headers,
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-store",
            "Connection": "close",
            "X-Content-Type-Options": "nosniff",
        }.items():
            self.send_header(k, v)
        self.end_headers()
        self.stream_started = True
        results = queue.Queue(maxsize=1)

        def execute():
            try:
                results.put((True, backend.execute(plan)))
            except Exception as error:
                results.put((False, error))

        worker = threading.Thread(target=execute, daemon=True)
        worker.start()
        try:
            while True:
                try:
                    ok, value = results.get(timeout=2)
                    break
                except queue.Empty:
                    self.wfile.write(b": processing\n\n")
                    self.wfile.flush()
            if not ok:
                raise value
            m.attach(value)
            if route == "/v1/responses":
                frames = responses.stream_frames(
                    responses.response(value, body)
                )
            else:

                def chat_frames():
                    for event in codegraff_adapter.sse_events(
                        value,
                        payload.get("stream_options", {}).get(
                            "include_usage", False
                        ),
                    ):
                        if not m.enabled:
                            event.pop("nanoattention", None)
                        yield (
                            "data: "
                            + json.dumps(event, ensure_ascii=False)
                            + "\n\n"
                        ).encode()
                    yield b"data: [DONE]\n\n"

                frames = chat_frames()
            for frame in frames:
                self.wfile.write(frame)
                if "first_event_ms" not in m.data:
                    self.wfile.flush()
                    m.data["first_event_ms"] = m.ms()
            self.wfile.flush()
            m.data["delivery_ms"] = m.ms()
        finally:
            if worker.is_alive():
                backend.abort()
                worker.join()


def create_server(port, backend, key, store):
    """Create an API server for a real native backend or a contract-test double."""
    server = LoopbackServer(port, ApiHandler)
    server.backend, server.api_key, server.store = backend, key, store
    return server
