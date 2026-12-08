"""Narrow server-to-server access to the selected inference endpoint."""

import json
import threading
import urllib.error
import urllib.parse
import urllib.request

from nanoagent.client import NoRedirect, endpoint
from nanoagent.config import validate_secret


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

    def request(self, path, method="GET", body=None, timeout=3):
        address, key = self.credentials()
        req = urllib.request.Request(
            address[:-3] + path,
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": "Bearer " + key,
                "Content-Type": "application/json",
            },
        )
        http = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )
        try:
            with http.open(req, timeout=timeout) as res:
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


def server_snapshot(store, backend):
    """Report hardware as measured on the inference process's host."""
    from nanoagent.hardware import sample

    return dict(
        hardware=sample(),
        native=store.setting("native", {}),
        tracing=store.setting("tracing"),
        model="qwen4-35b-a3b",
        context=backend.context,
        worker_starts=backend.worker_starts,
        failures=backend.failures,
    )
