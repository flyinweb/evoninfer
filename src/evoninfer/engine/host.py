"""Restart the local inference runtime while holding the original model lease."""

import json
import os
import threading
import uuid
from concurrent.futures import Future

from evoninfer import preferences
from evoninfer.api import create_server
from evoninfer.http import RequestError


def close_backend(backend):
    """Release the guard, native model and admission resources in shutdown order."""
    backend.gate.shutdown()
    backend.guard.close()
    backend.abort()
    backend.gate.wait_idle(5)
    backend.close()


class EngineHost:
    """Keep requests on one model owner while replacing the serving backend."""

    def __init__(self, profile, key, store, build, *, qualify=None):
        self.qualify = qualify
        self.store, self.build = store, build
        self.lock = threading.Lock()
        self.pending = None
        self.closed = False
        self.stop_requested = False
        self.timeout = 0.5
        backend = build(profile)
        self.server = None
        try:
            self.server = create_server(profile["port"], backend, key, store)
            if qualify:
                qualify(store, backend, self.server.runtime_id)
            self.attach(self.server, profile)
        except BaseException:
            if self.server is not None:
                self.server.server_close()
            close_backend(backend)
            raise

    def attach(self, server, profile):
        """Expose owner-only control and track the actual listener for Studio."""
        server.timeout = self.timeout
        server.restart_engine = self.restart
        server.stop_engine = self.stop
        endpoint = self.url(server)
        limits = dict(
            endpoint=endpoint,
            context=profile["context"],
            maximum=profile["max_tokens"],
        )
        with self.store.connection() as db:
            db.executemany(
                "INSERT OR REPLACE INTO settings VALUES (?, ?)",
                (
                    ("local_endpoint", json.dumps(endpoint)),
                    ("local_bot_limits", json.dumps(limits)),
                ),
            )

    @staticmethod
    def url(server):
        return f"http://127.0.0.1:{server.server_port}/v1"

    def stop(self, runtime_id):
        """Close admission before acknowledging a stop for this runtime generation."""
        with self.lock:
            if (
                self.closed
                or self.pending
                or runtime_id != self.server.runtime_id
            ):
                raise RequestError(
                    "The engine changed. Refresh and try again.",
                    409,
                    "engine_changed",
                )
            if (
                not self.stop_requested
                and not self.server.backend.gate.pause_if_idle()
            ):
                raise RequestError(
                    "The server has active requests. Try again when they finish.",
                    409,
                    "engine_busy",
                )
            self.stop_requested = True
            return {"stopping": True, "runtime_id": runtime_id}

    def restart(self, runtime_id, profile):
        """Queue one validated restart only when all admitted work has finished."""
        profile = preferences.validate(profile)
        with self.lock:
            if (
                self.closed
                or self.stop_requested
                or self.pending
                or runtime_id != self.server.runtime_id
            ):
                raise RequestError(
                    "The engine changed. Refresh Settings and try again.",
                    409,
                    "engine_changed",
                )
            gate = self.server.backend.gate
            if not gate.pause_if_idle():
                raise RequestError(
                    "Finish the active requests before restarting the engine.",
                    409,
                    "engine_busy",
                )
            future = Future()
            self.pending = profile, future
        return future.result()

    def handle_request(self):
        """Replace listeners only on their serving thread."""
        self.server.handle_request()
        with self.lock:
            pending = self.pending
        if pending is None:
            return
        profile, future = pending
        try:
            result = self.replace(profile)
        except Exception as error:
            self.server.backend.gate.resume()
            future.set_exception(error)
        else:
            future.set_result(result)
        finally:
            with self.lock:
                self.pending = None

    def replace(self, profile):
        """Prepare the new listener and tokenizer before retiring the idle model."""
        old = self.server
        listener = old
        if profile["port"] != old.server_port:
            try:
                listener = create_server(
                    profile["port"], old.backend, old.api_key, self.store
                )
            except OSError as error:
                raise RequestError(
                    "The requested API port is unavailable. The current engine is still running.",
                    409,
                    "port_unavailable",
                ) from error
        previous = {
            key: os.environ.get(key)
            for key in (*preferences.ENV.values(), "NANO_SESSION_SLOTS")
        }
        backend = None
        try:
            preferences.apply_environment(profile)
            backend = self.build(profile)
            generation = uuid.uuid4().hex
            if self.qualify:
                # Keep the previous configuration recoverable without loading
                # two copies of the model into unified memory during the check.
                if not old.backend.unload_if_idle():
                    raise ValueError(
                        "The previous worker could not release the model."
                    )
                self.qualify(self.store, backend, generation)
            self.attach(listener, profile)
        except BaseException:
            if backend is not None:
                close_backend(backend)
            if listener is not old:
                listener.server_close()
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            raise
        close_backend(old.backend)
        if listener is not old:
            old.server_close()
        listener.backend = backend
        listener.runtime_id = generation
        self.server = listener
        return dict(
            runtime_id=listener.runtime_id,
            endpoint=self.url(listener),
            profile=backend.profile,
        )

    def server_close(self):
        """Finish a pending waiter and release the final model on process exit."""
        with self.lock:
            self.closed = True
            if self.pending and not self.pending[1].done():
                self.pending[1].set_exception(
                    RequestError("The engine is shutting down.", 503)
                )
                self.pending = None
        self.server.server_close()
        close_backend(self.server.backend)
