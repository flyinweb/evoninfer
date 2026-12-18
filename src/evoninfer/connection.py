"""Narrow server-to-server access to the selected inference endpoint."""

import json
import threading
import urllib.error
import urllib.parse
import urllib.request

from evoninfer.client import NoRedirect, endpoint
from evoninfer.config import validate_secret


class Connection:
    """Keep the selected bearer credential in memory and out of browser JSON."""

    def __init__(self, url, key):
        self._lock = threading.Lock()
        self.configure(url, key)

    def configure(self, url, key):
        address = endpoint(url)
        secret = validate_secret(key)
        with self._lock:
            self._url, self._key = address, secret

    def credentials(self):
        with self._lock:
            return self._url, self._key

    def open(
        self,
        path,
        method="GET",
        body=None,
        *,
        timeout=3,
        trace=None,
        expected=None,
    ):
        """Open an authenticated upstream response, with redirects disabled."""
        address, key = self.credentials()
        if expected is not None and expected != address:
            raise BlockingIOError(
                "The selected server changed. Refresh the connection."
            )
        req = urllib.request.Request(
            address[:-3] + path,
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
                **({"X-Evoninfer-Trace": trace} if trace else {}),
            },
        )
        http = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )
        return http.open(req, timeout=timeout)

    def request(self, path, method="GET", body=None, timeout=3):
        try:
            with self.open(path, method, body, timeout=timeout) as res:
                data = res.read(1024 * 1024 + 1)
        except urllib.error.HTTPError as exc:
            raise ConnectionError(
                f"Inference server returned HTTP {exc.code}"
            ) from exc
        except (OSError, urllib.error.URLError) as exc:
            raise ConnectionError("Inference server is unreachable") from exc
        if len(data) > 1024 * 1024:
            raise ConnectionError("Diagnostic response is too large")
        try:
            return json.loads(data)
        except (UnicodeError, ValueError) as exc:
            raise ConnectionError("Server returned invalid JSON") from exc


def server_snapshot(store, backend, runtime_id=None):
    """Report hardware as measured on the inference process's host."""
    from evoninfer.hardware import sample

    previous = store.setting("native", {})
    process = getattr(getattr(backend, "native", None), "process", None)
    live = process is not None and process.poll() is None
    fresh = previous.get("runtime_id") == runtime_id and (
        not hasattr(backend, "native") or live
    )
    return dict(
        hardware=sample(),
        native=previous if fresh else {},
        previous_native_sample_at=previous.get("sampled_at")
        if not fresh
        else None,
        worker_pid=process.pid if live else None,
        engine_profile=getattr(backend, "profile", {}),
        startup=getattr(backend, "startup", None),
        memory_guard=backend.guard.snapshot()
        if hasattr(backend, "guard")
        else {},
        runtime_id=runtime_id,
        tracing=store.setting("tracing"),
        model="qwen4-35b-a3b",
        context=backend.context,
        agent_prefix=dict(
            getattr(backend, "prefix_stats", {}),
            enabled=getattr(backend, "store", None) is not None
            and hasattr(backend, "prefix_stats"),
            compact=getattr(backend, "compact", False),
            joined_tail=getattr(backend, "join_tail", False),
            fused_gate=getattr(backend, "fused", False),
        ),
        worker_starts=backend.worker_starts,
        failures=backend.failures,
    )
