"""Authenticated OpenAI-compatible loopback API and request instrumentation."""

import contextlib
import hashlib
import json
import logging
import os
import queue
import threading
import uuid

from evoninfer import config, keys, responses, structured, telemetry
from evoninfer.http import Handler, LoopbackServer, RequestError
from evoninfer.peer import check_peer
from evoninfer.stream_wait import wait_for_frame
from evoninfer.streaming import GenerationFrames
from evoninfer.usage import PERIODS, Usage
from evoninfer.vendor import qwen4_adapter


def _model(model, context):
    return dict(
        id=model,
        object="model",
        created=0,
        owned_by="evoninfer",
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
    cache_key = payload.get("prompt_cache_key")
    if cache_key is not None and (
        not isinstance(cache_key, str)
        or not cache_key.strip()
        or len(cache_key) > 256
    ):
        raise RequestError(
            "prompt_cache_key must be a nonblank string of at most 256 characters"
        )
    if "nanoattention_options" in payload and not isinstance(
        payload["nanoattention_options"], dict
    ):
        raise RequestError("nanoattention_options must be an object")
    # Validate public options before allocating/evicting a conversation slot.
    qwen4_adapter.validate_qwen4_options(
        structured.adapter_payload(payload), 2**31 - 1
    )


class ApiHandler(Handler):
    """Own one measurement and one admission permit for the full request."""

    def setup(self):
        super().setup()
        self.server.usage.mark(self.connection)

    def finish(self):
        try:
            super().finish()
        finally:
            self.server.usage.close(self.connection)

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
        if route.startswith("/evoninfer/"):
            route = "/nano/" + route.removeprefix("/evoninfer/")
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
        usage_key = None
        headers = {"X-Request-ID": m.data["id"]}
        try:
            self.guard_host()
            public_api = route.startswith("/v1/")
            if not public_api:
                self.server.usage.mark(self.connection, phase="management")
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
            owner = self.bearer(self.server.api_key)
            self.application_id = None
            if (
                not owner
                and len(self.headers.get_all("Authorization", [])) == 1
            ):
                self.application_id = keys.identify(
                    self.server.store, self.headers.get("Authorization")
                )
            if not owner and not self.application_id:
                if public_api:
                    usage_key = "denied"
                raise RequestError(
                    "Invalid bearer credential", 401, "invalid_api_key"
                )
            authorized = True
            if public_api:
                usage_key = self.application_id or "owner"
                self.server.usage.mark(self.connection, usage_key)
            if route.startswith("/nano/"):
                authorized = False  # Control-plane polling must not populate request traces.
                from evoninfer.connection import server_snapshot

                store = self.server.store
                if not owner:
                    raise RequestError(
                        "Owner credential required", 403, "insufficient_scope"
                    )
                if method == "GET" and route == "/nano/diagnostics":
                    result = server_snapshot(
                        store, self.server.backend, self.server.runtime_id
                    )
                    result["restart_supported"] = hasattr(
                        self.server, "restart_engine"
                    )
                    result["stop_supported"] = hasattr(
                        self.server, "stop_engine"
                    )
                    result["background_service"] = (
                        os.environ.get("EVONINFER_SERVICE_MANAGED") == "1"
                    )
                elif method == "GET" and (
                    route == "/nano/usage" or route.startswith("/nano/usage/")
                ):
                    period = (
                        route.removeprefix("/nano/usage/")
                        if route != "/nano/usage"
                        else "7"
                    )
                    if period not in {str(value) for value in PERIODS}:
                        raise RequestError("Choose a supported usage period")
                    result = self.server.usage.snapshot(int(period))
                elif method == "GET" and route == "/nano/service-summary":
                    usage = self.server.usage.snapshot(1)
                    guard = getattr(self.server.backend, "guard", None)
                    result = {
                        "runtime_id": self.server.runtime_id,
                        "stop_supported": hasattr(self.server, "stop_engine"),
                        "background_service": os.environ.get(
                            "EVONINFER_SERVICE_MANAGED"
                        )
                        == "1",
                        "memory_bytes": guard.snapshot().get("accounted_bytes")
                        if guard
                        else None,
                        **{
                            k: usage[k]
                            for k in (
                                "open_connections",
                                "generating",
                                "queued",
                                "totals",
                                "as_of",
                            )
                        },
                        "keys": [
                            {"name": k["name"], "requests": k["requests"]}
                            for k in usage["keys"]
                            if k["requests"]
                        ][:5],
                    }
                elif method == "POST" and route == "/nano/stop":
                    command = self.body(1024)
                    stop = getattr(self.server, "stop_engine", None)
                    if stop is None:
                        raise RequestError(
                            "This engine is managed externally.", 409
                        )
                    result = stop(command.get("runtime_id"))
                elif method == "POST" and route == "/nano/restart":
                    command = self.body(8192)
                    restart = getattr(self.server, "restart_engine", None)
                    if restart is None:
                        raise RequestError(
                            "This engine has no local restart supervisor.",
                            409,
                            "restart_unavailable",
                        )
                    try:
                        result = restart(
                            command.get("runtime_id"), command.get("profile")
                        )
                    except RequestError:
                        raise
                    except ValueError as error:
                        raise RequestError(str(error)) from error
                elif route == "/nano/keys" and method == "GET":
                    result = {"items": keys.catalog(store)}
                elif route == "/nano/keys" and method == "POST":
                    result = keys.issue(store, self.body(2048).get("name"))
                elif route.startswith("/nano/keys/") and method == "DELETE":
                    try:
                        keys.revoke(store, route.removeprefix("/nano/keys/"))
                    except KeyError:
                        raise RequestError(
                            "Application key not found", 404, "not_found"
                        ) from None
                    result = {"revoked": True}
                elif route == "/nano/unload" and method == "POST":
                    unload = getattr(
                        self.server.backend, "unload_if_idle", None
                    )
                    if unload is None or not unload():
                        raise RequestError(
                            "Engine is busy. Wait for active calls to finish.",
                            409,
                            "engine_busy",
                        )
                    result = {"unloaded": True}
                elif route == "/nano/credential" and method == "PUT":
                    replacement = self.body(2048).get("key")
                    if not isinstance(replacement, str):
                        raise RequestError("Enter a new local API key")
                    with self.server.credential_lock:
                        if not self.bearer(self.server.api_key):
                            raise RequestError(
                                "Credential already changed", 401
                            )
                        config.replace_local_key(replacement)
                        self.server.api_key = replacement
                    result = {"changed": True}
                elif route == "/nano/activity" and method == "GET":
                    with self.server.trace_ready:
                        active = tuple(self.server.recording.values())
                    result = {
                        "items": [
                            call.snapshot()
                            for call in active
                            if call.data["route"]
                            in ("/v1/chat/completions", "/v1/responses")
                        ]
                    }
                elif route == "/nano/traces" and method == "GET":
                    result = {"items": store.rows("traces", 100)}
                elif route == "/nano/traces" and method == "DELETE":
                    store.clear_traces()
                    result = {"cleared": True}
                elif method == "GET" and route.startswith("/nano/traces/"):
                    request_id = route.rsplit("/", 1)[-1]
                    # The peer can finish reading the body while its handler
                    # is still committing the delivery span to the journal.
                    with self.server.trace_ready:
                        self.server.trace_ready.wait_for(
                            lambda: request_id not in self.server.recording,
                            timeout=2,
                        )
                    try:
                        result = store.get("traces", request_id)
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
            legacy_trace = self.headers.get("X-Nano-Trace")
            trace = self.headers.get("X-Evoninfer-Trace", legacy_trace)
            if legacy_trace is not None and legacy_trace != trace:
                raise RequestError("Trace headers disagree")
            if trace not in (None, "on", "off"):
                raise RequestError("Request tracing expects on or off")
            m.enabled = (
                self.server.store.setting("tracing")
                if trace is None
                else trace == "on"
            )
            if m.enabled:
                with self.server.trace_ready:
                    self.server.recording[m.data["id"]] = m
            headers["X-Nano-Trace"] = "on" if m.enabled else "off"
            headers["X-Evoninfer-Trace"] = headers["X-Nano-Trace"]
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
            guard = getattr(self.server.backend, "guard", None)
            if guard and guard.blocked and getattr(exc, "status", 502) >= 500:
                exc = guard.budget_error()
            status = getattr(exc, "status", 502)
            m.data["error"] = getattr(
                exc,
                "code",
                "invalid_request" if status < 500 else "inference_error",
            )
            if getattr(self, "stream_started", False):
                self.close_connection = True
                with contextlib.suppress(OSError):
                    error = {
                        "message": "Inference interrupted",
                        "type": "server_error",
                    }
                    public_errors = {
                        "structured_output_invalid": "Generated answer violated the requested JSON contract.",
                        "structured_output_refused": "The model declined the structured answer.",
                    }
                    code = m.data["error"]
                    if code in public_errors:
                        error.update(code=code, message=public_errors[code])
                    self.wfile.write(
                        b"event: error\ndata: "
                        + json.dumps(
                            {"error": error}, separators=(",", ":")
                        ).encode()
                        + b"\n\ndata: [DONE]\n\n"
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
            if usage_key is not None:
                try:
                    self.server.usage.record(usage_key, status, m.data)
                except Exception:
                    logging.getLogger(__name__).exception(
                        "API usage could not be stored"
                    )
            if authorized:
                try:
                    m.finish(self.server.store, status, self.server.runtime_id)
                except Exception:
                    logging.getLogger(__name__).warning(
                        "Performance sample could not be stored"
                    )
                finally:
                    if m.enabled:
                        with self.server.trace_ready:
                            self.server.recording.pop(m.data["id"], None)
                            self.server.trace_ready.notify_all()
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
        root = structured.schema(payload)
        if self.headers.get("X-EvonInfer-Fit-Output") == "1":
            options = payload.get("nanoattention_options", {})
            if not isinstance(options, dict):
                raise RequestError(
                    "Expected an object for nanoattention_options"
                )
            payload["nanoattention_options"] = {
                **options,
                "fit_output_to_context": True,
            }
        if self.application_id:
            identity = json.dumps(
                [self.application_id, payload.get("user")],
                separators=(",", ":"),
            ).encode()
            payload = dict(
                payload,
                user="application-" + hashlib.sha256(identity).hexdigest(),
            )
        backend = self.server.backend
        m.data.update(
            stream=bool(payload.get("stream")),
            tool_count=len(payload.get("tools") or []),
        )
        start = m.ms()
        self.server.usage.mark(
            self.connection, self.application_id or "owner", "queued"
        )
        with m.span("queue"):
            acquired = (
                backend.gate.acquire_for(payload)
                if hasattr(backend.gate, "acquire_for")
                else backend.gate.acquire(blocking=False)
            )
        m.data["queue_ms"] = round(m.ms() - start, 3)
        if not acquired:
            self.server.usage.mark(
                self.connection, self.application_id or "owner"
            )
            raise RequestError(
                "Local inference queue is full", 429, "queue_full"
            )
        try:
            # A reset while queued must not replace another user's warm state.
            check_peer(self.connection)
            self.server.usage.mark(
                self.connection, self.application_id or "owner", "generating"
            )
            tick = m.ms()
            guard = getattr(backend, "guard", None)
            if guard:
                guard.check()
            with m.span("prepare"):
                if hasattr(backend, "prepare_scoped"):
                    plan = backend.prepare_scoped(payload, self.application_id)
                else:
                    plan = backend.prepare(payload)
            m.data["prepare_ms"] = round(m.ms() - tick, 3)
            if payload.get("stream"):
                self._stream(backend, plan, route, body, m, headers, root)
            else:
                result = m.execute(backend, plan)
                if root is not None:
                    structured.verify_result(result, root)
                m.attach(result)
                output = (
                    responses.response(result, body)
                    if route == "/v1/responses"
                    else dict(result)
                )
                if not m.enabled:
                    output.pop("nanoattention", None)
                with m.span("delivery"):
                    self.json(200, output, headers)
                m.data["delivery_ms"] = m.ms()
        finally:
            backend.gate.release()
            self.server.usage.mark(
                self.connection, self.application_id or "owner"
            )

    def _stream(self, backend, plan, route, body, m, headers, root):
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
        results = queue.SimpleQueue()
        frames = GenerationFrames(route, body, m.enabled)
        if root is None and hasattr(backend, "stream_plan"):
            plan = backend.stream_plan(
                plan, lambda field, text: results.put(("delta", (field, text)))
            )

        def execute():
            try:
                results.put(("done", m.execute(backend, plan)))
            except Exception as error:
                results.put(("error", error))

        def deliver(items, *, mark=False):
            for frame in items:
                self.wfile.write(frame)
                self.wfile.flush()
                if mark and "first_event_ms" not in m.data:
                    m.data["first_event_ms"] = m.ms()
                    moment = telemetry.clock()
                    m.interval("first_event", moment, moment)

        deliver(frames.start())
        worker = threading.Thread(target=execute, daemon=True)
        worker.start()
        finished = False
        try:
            while not finished:
                try:
                    # Strict output stays buffered until verification. Detect
                    # resets during that silence without sending more events.
                    kind, value = (
                        wait_for_frame(results, self.connection)
                        if root is not None
                        else results.get(timeout=2)
                    )
                except queue.Empty:
                    deliver([b": processing\n\n"])
                    continue
                if kind == "delta":
                    deliver(frames.delta(*value), mark=True)
                else:
                    finished = True
                    if kind == "error":
                        raise value
                    if root is not None:
                        structured.verify_result(value, root)
                    m.attach(value)
                    with m.span("delivery"):
                        deliver(frames.finish(value), mark=True)
            m.data["delivery_ms"] = m.ms()
        finally:
            if not finished:
                backend.abort()
            worker.join()


def create_server(port, backend, key, store):
    """Create an API server for a real native backend or a contract-test double."""
    server = LoopbackServer(port, ApiHandler)
    server.runtime_id = uuid.uuid4().hex
    server.credential_lock = threading.Lock()
    server.trace_ready = threading.Condition()
    server.recording = {}
    server.usage = Usage(store)
    server.backend, server.api_key, server.store = backend, key, store
    return server
