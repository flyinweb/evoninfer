"""Loopback HTTP boundaries shared by the API and browser console."""

import hmac
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

MAX_BODY = 8 * 1024 * 1024


class RequestError(ValueError):
    """A client-visible error with an explicit HTTP status."""

    def __init__(self, message, status=400, code=None):
        super().__init__(message)
        self.status = status
        if code is None:
            code = "server_error" if status >= 500 else "invalid_request"
        self.code = code


class LoopbackServer(ThreadingHTTPServer):
    """Serve local connections with bounded idle socket timeouts."""

    daemon_threads = True
    request_queue_size = 32

    def __init__(self, port, handler):
        if not 0 <= port <= 65535:
            raise ValueError("Port must be between 0 and 65535")
        super().__init__(("127.0.0.1", port), handler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(15)
        return connection, address


class Handler(BaseHTTPRequestHandler):
    """Validate same-origin requests and send consistent JSON errors."""

    protocol_version = "HTTP/1.1"
    server_version = "evoninfer"
    sys_version = ""

    def log_message(self, format, *args):
        # Paths, query parameters and Authorization headers may contain secrets.
        pass

    def guard_host(self):
        port = self.server.server_port
        authorities = {f"localhost:{port}", f"127.0.0.1:{port}"}
        if port == 80:
            authorities.update(("localhost", "127.0.0.1"))
        if (
            len(self.headers.get_all("Host", [])) != 1
            or self.headers.get("Host") not in authorities
        ):
            raise RequestError("Local host required", 403, "origin_denied")
        origin = self.headers.get("Origin")
        if origin and origin != "http://" + self.headers["Host"]:
            raise RequestError(
                "Cross-origin request denied", 403, "origin_denied"
            )
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            raise RequestError(
                "Cross-site request denied", 403, "origin_denied"
            )

    def bearer(self, expected):
        value = self.headers.get("Authorization", "")
        return len(
            self.headers.get_all("Authorization", [])
        ) == 1 and hmac.compare_digest(
            value.encode(), ("Bearer " + expected).encode()
        )

    @property
    def route(self):
        return urlsplit(self.path).path

    def body(self, maximum=MAX_BODY):
        if self.headers.get_content_type() != "application/json":
            raise RequestError(
                "Expected application/json", 415, "unsupported_media_type"
            )
        sizes = self.headers.get_all("Content-Length", [])
        if (
            len(sizes) != 1
            or self.headers.get("Transfer-Encoding")
            or not sizes[0].isascii()
            or not sizes[0].isdecimal()
        ):
            raise RequestError("One numeric Content-Length is required")
        size = int(sizes[0])
        if not 0 < size <= maximum:
            raise RequestError(
                "Body exceeds the allowed size", 413, "body_size"
            )
        try:
            raw = self.rfile.read(size)
        except (TimeoutError, socket.timeout) as exc:
            raise RequestError(
                "Timed out reading request", 408, "read_timeout"
            ) from exc
        if len(raw) != size:
            raise RequestError("Incomplete request body")

        def invalid(_):
            raise ValueError("nonfinite value")

        try:
            obj = json.loads(raw, parse_constant=invalid)
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise RequestError("Invalid JSON") from exc
        if not isinstance(obj, dict):
            raise RequestError("Expected a JSON object")
        return obj

    def send_bytes(self, status, data, content_type, headers=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def json(self, status, obj, headers=None):
        self.send_bytes(
            status,
            json.dumps(obj, ensure_ascii=False, allow_nan=False).encode(),
            "application/json; charset=utf-8",
            headers,
        )

    def error_json(self, error, headers=None):
        status = getattr(error, "status", 500)
        code = getattr(
            error, "code", "invalid_request" if status < 500 else "server_error"
        )
        category = {401: "authentication_error", 429: "rate_limit_error"}.get(
            status, "invalid_request_error" if status < 500 else "server_error"
        )
        message = (
            str(error)
            if status < 500
            else "Inference or local service unavailable"
        )
        headers = dict(headers or {})
        if status == 429:
            headers["Retry-After"] = "1"
        if status == 401:
            headers["WWW-Authenticate"] = "Bearer"
        self.json(
            status,
            {
                "error": {
                    "type": category,
                    "message": message,
                    "param": None,
                    "code": code,
                    **(
                        {"diagnostic": error.diagnostic}
                        if hasattr(error, "diagnostic")
                        else {}
                    ),
                }
            },
            headers,
        )
