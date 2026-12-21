"""Serve the shared web/desktop client with short-lived browser credentials."""

import contextlib
import json
import mimetypes
import os
import plistlib
import re
import secrets
import sys
import threading
import time
from http.cookies import SimpleCookie
from pathlib import Path

from evoninfer import (
    code_eval,
    datasets,
    keys,
    playground,
    preferences,
    setup_plan,
    startup,
)
from evoninfer.bot import Bot
from evoninfer.config import (
    api_key,
    configured_api_url,
    explicit_api_key,
    local_secret,
    state_dir,
)
from evoninfer.connection import Connection
from evoninfer.evaluation import Runs
from evoninfer.http import Handler, LoopbackServer, RequestError
from evoninfer.setup import Setup, local_connection
from evoninfer.store import Store
from evoninfer.usage import PERIODS

STATIC = Path(__file__).parent / "static"
CSP = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
ASSETS = {
    "app.js",
    "startup.js",
    "ui.js",
    "views.js",
    "usage.js",
    "dialogs.js",
    "settings.js",
    "setup.js",
    "profiles.js",
    "transfer.js",
    "reports.js",
    "reports.css",
    "setup.css",
    "timeline.js",
    "playground.js",
    "playground-protocol.js",
    "playground-format.js",
    "playground.css",
    "workspace.css",
    "refract.css",
    "signal.js",
    "bot.js",
    "bot-frame.css",
    "bot-frame.js",
    "lens.js",
    "style.css",
    "brand.png",
    "geist.woff2",
    "startup-error.html",
}


def client_build():
    """Read the actual desktop build, including same-version installer rebuilds."""
    if not getattr(sys, "frozen", False):
        return None
    try:
        info = Path(sys.executable).resolve().parents[1] / "Info.plist"
        bundle = plistlib.loads(info.read_bytes())
        if bundle.get("CFBundleIdentifier") == "app.evoninfer.studio":
            return bundle.get("CFBundleVersion")
    except (OSError, ValueError, plistlib.InvalidFileException):
        return None
    return None


class Sessions:
    """Exchange one-use launch tickets for scoped, expiring browser sessions."""

    def __init__(self, port):
        self.cookie_name = f"nano_session_{port}"
        self.tickets = {}
        self.sessions = {}
        self.lock = threading.Lock()

    def _issue(self, items, ttl):
        now = time.monotonic()
        for key in list(items):
            if items[key] <= now:
                del items[key]
        if len(items) >= 32:
            del items[next(iter(items))]
        key = secrets.token_urlsafe(32)
        items[key] = now + ttl
        return key

    def ticket(self):
        with self.lock:
            return self._issue(self.tickets, 180)

    def exchange(self, key):
        with self.lock:
            if (
                not isinstance(key, str)
                or self.tickets.pop(key, 0) <= time.monotonic()
            ):
                raise RequestError(
                    "Launch link expired. Reopen Studio or use evoninfer open.",
                    401,
                    "expired_ticket",
                )
            return self._issue(self.sessions, 12 * 3600)

    def valid(self, headers):
        cookie = SimpleCookie()
        with contextlib.suppress(Exception):
            cookie.load(headers.get("Cookie", ""))
        key = cookie.get(self.cookie_name)
        with self.lock:
            return bool(
                key and self.sessions.get(key.value, 0) > time.monotonic()
            )


class StudioHandler(Handler):
    """Expose dataset and observability operations to the authenticated UI."""

    def do_GET(self):
        self.dispatch("GET")

    def do_POST(self):
        self.dispatch("POST")

    def do_PUT(self):
        self.dispatch("PUT")

    def do_DELETE(self):
        self.dispatch("DELETE")

    def dispatch(self, method):
        try:
            self.guard_host()
            route = self.route
            if method == "GET" and (
                route == "/" or route.lstrip("/") in ASSETS
            ):
                name = "index.html" if route == "/" else route.lstrip("/")
                file = STATIC / name
                self.send_bytes(
                    200,
                    file.read_bytes(),
                    mimetypes.guess_type(file.name)[0] or "text/plain",
                    {"Content-Security-Policy": CSP, "X-Frame-Options": "DENY"},
                )
                return
            if route == "/api/tickets" and method == "POST":
                if not self.bearer(self.server.admin):
                    raise RequestError("Console credential required", 401)
                self.json(200, {"launch_url": self.server.launch_url()})
                return
            if (
                route == "/api/local-server"
                and self.server.menu_key
                and self.bearer(self.server.menu_key)
            ):
                self.json(200, self.local_server(method))
                return
            if method != "GET" and self.headers.get("X-Nano-UI") != "1":
                raise RequestError("UI request header required", 403)
            if route == "/api/session" and method == "POST":
                session = self.server.sessions.exchange(
                    self.body(1024).get("ticket")
                )
                self.json(
                    200,
                    {"ready": True},
                    {
                        "Set-Cookie": self.server.sessions.cookie_name
                        + "="
                        + session
                        + "; HttpOnly; SameSite=Strict; Path=/; Max-Age=43200"
                    },
                )
                return
            if not self.server.sessions.valid(self.headers):
                raise RequestError("Open EvonWork or use evoninfer open.", 401)
            if route == "/bot/frame" and method == "GET":
                port, ticket = self.server.bot.entry()
                host = (
                    "localhost"
                    if self.headers.get("Host", "").startswith("localhost:")
                    else "127.0.0.1"
                )
                origin = f"http://{host}:{port}"
                frame = (
                    '<!doctype html><html lang="en"><meta charset="utf-8">'
                    '<meta name="viewport" content="width=device-width,initial-scale=1">'
                    '<script defer src="/bot-frame.js"></script><title>EvonBot · EvonWork</title><link rel="stylesheet" href="/bot-frame.css">'
                    f'<iframe title="EvonBot workspace" src="{origin}/_entry?ticket={ticket}" '
                    'sandbox="allow-scripts allow-same-origin allow-forms allow-downloads allow-modals allow-popups" '
                    'allow="clipboard-write" referrerpolicy="no-referrer"></iframe></html>'
                )
                self.send_bytes(
                    200,
                    frame.encode(),
                    "text/html; charset=utf-8",
                    {
                        "Content-Security-Policy": f"default-src 'none'; script-src 'self'; style-src 'self'; frame-src {origin}; frame-ancestors 'self'; base-uri 'none'",
                        "X-Frame-Options": "SAMEORIGIN",
                    },
                )
                return
            if method == "POST" and route in playground.ROUTES:
                playground.generate(
                    self, self.server.connection, playground.ROUTES[route]
                )
                return
            result = self.action(method, route)
            self.json(200, result)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            if isinstance(exc, RequestError):
                error = exc
            elif isinstance(exc, KeyError):
                error = RequestError("Item not found", 404)
            elif isinstance(exc, (FileExistsError, BlockingIOError)):
                error = RequestError(str(exc), 409, "conflict")
            elif isinstance(exc, PermissionError):
                error = RequestError(str(exc), 403, "forbidden")
            elif isinstance(exc, ConnectionError):
                error = RequestError(str(exc), 503, "unavailable")
            elif isinstance(exc, (ValueError, TypeError)):
                error = RequestError(str(exc), 400)
            else:
                error = RequestError("EvonWork operation failed", 500)
            diagnostic = getattr(exc, "startup_diagnostic", None)
            if diagnostic:
                error.diagnostic = diagnostic
            self.error_json(error)

    def start_operation(self, setup, operation, *args):
        """Only authenticated lifecycle calls can publish a startup incident."""
        try:
            return operation(*args)
        except Exception as exc:
            restarting = operation == setup.restart
            diagnostic = startup.failure(exc, fallback=17 if restarting else 18)
            exc.startup_diagnostic = diagnostic
            if not restarting and setup.local():
                with contextlib.suppress(BlockingIOError):
                    with setup._lock():
                        current = setup.store.setting("server_start", None)
                        if not current or current["state"] != "starting":
                            setup.store.set(
                                "server_start",
                                dict(state="failed", diagnostic=diagnostic),
                            )
            raise

    def local_server(self, method):
        """Expose only local model lifecycle and redacted usage to the native menu."""
        server = self.server
        setup = server.setup if server.setup.local() else server.local_manager
        if setup is server.local_manager:
            setup.connection.configure(
                *local_connection(server.store).credentials()
            )
        if method == "GET":
            from urllib.parse import urlsplit

            policy = setup.service_policy()
            try:
                result = setup.connection.request(
                    "/nano/service-summary", timeout=2
                )
            except ConnectionError:
                occupied = urlsplit(setup.connection.credentials()[0]).port
                from evoninfer import setup_runtime

                return {
                    "online": False,
                    "startup": setup.startup_status(policy, False),
                    "has_saved_profile": bool(
                        setup.library.read()["default"] or setup.saved_choice()
                    ),
                    "occupied": setup_runtime.occupied(occupied or 80),
                    "policy": policy,
                }
            setup.startup_status(policy, True)
            result.pop("startup", None)
            ready = setup.store.setting("setup_last_ready", {}) or {}
            if ready.get("profile_id") and ready.get("result", {}).get(
                "runtime_id"
            ) == result.get("runtime_id"):
                for item in setup.library.read()["items"]:
                    if (
                        item["id"] == ready["profile_id"]
                        and item["choice"] == ready["choice"]
                    ):
                        result["profile_name"] = item["name"]
                        break
            return {**result, "online": True, "policy": policy}
        if method != "POST":
            raise RequestError("Unsupported service action", 405)
        value = self.body(1024)
        if value.get("action") == "start":
            return self.start_operation(setup, setup.start_saved)
        if value.get("action") == "stop":
            return setup.stop_local(value.get("runtime_id"))
        raise ValueError("Choose Start or Stop.")

    def action(self, method, route):
        store = self.server.store
        conn = self.server.connection
        if method == "GET" and route.startswith("/api/usage/"):
            days = route.removeprefix("/api/usage/")
            if days not in {str(value) for value in PERIODS}:
                raise ValueError("Choose a supported usage period")
            return conn.request("/nano/usage/" + days)
        if route == "/api/local-server":
            return self.local_server(method)
        if method == "POST" and route == "/api/engine/background":
            return self.server.setup.set_background(
                self.body(1024).get("enabled")
            )
        if method == "POST" and route == "/api/engine/start":
            self.body(1024)
            return self.start_operation(
                self.server.setup, self.server.setup.start_saved
            )
        if method == "POST" and route == "/api/engine/report-issue":
            if (
                not self.server.menu_key
                or sys.platform != "darwin"
                or self.body(128) != {}
            ):
                raise PermissionError(
                    "Open the issue form from EvonWork on macOS."
                )
            import subprocess

            subprocess.run(
                ["/usr/bin/open", startup.ISSUE_URL], check=True, timeout=5
            )
            return {"opened": True}
        if method == "POST" and route == "/api/engine/restart":
            return self.start_operation(
                self.server.setup, self.server.setup.restart, self.body(2048)
            )
        if route == "/api/bot" and method == "GET":
            return self.server.bot.status()
        if route == "/api/bot/storage" and method in ("GET", "POST"):
            from evoninfer import chat_storage

            data = self.body(1024) if method == "POST" else {}
            return chat_storage.configure(
                self.server.bot,
                data.get("action", "status"),
                encrypted=data.get("encrypted", False),
                key=data.get("id"),
            )
        if route == "/api/bot/sites" and method in ("GET", "POST"):
            from evoninfer import work_access

            path = self.server.bot.root / "allowed-sites.json"
            if method == "GET":
                return work_access.read(path)
            data = self.body(2048)
            action = data.get("action")
            return work_access.edit(
                path, action, data.get("mode" if action == "mode" else "site")
            )
        if route == "/api/bot/mac-permission" and method == "POST":
            from evoninfer import work_access

            data = self.body(1024)
            return work_access.mac_permission(
                data.get("action"), data.get("pane")
            )
        if route == "/api/bot/reconnect" and method == "POST":
            self.body(1024)
            return self.server.bot.reconnect()
        if route == "/api/bot/recording" and method == "POST":
            return self.server.bot.record(self.body(1024).get("enabled"))
        if route == "/api/bot/start" and method == "POST":
            return self.server.bot.start(self.body(8192).get("workspace", ""))
        if route == "/api/settings/mode" and method == "POST":
            mode = self.body(1024).get("mode")
            if mode not in ("bot", "server"):
                raise ValueError("Choose Work or Server")
            store.set("studio_mode", mode)
            return {"mode": mode}
        if route == "/api/settings/workspace-guide" and method == "POST":
            if self.body(1024).get("seen") is not True:
                raise ValueError("Expected a completed workspace guide")
            store.set("workspace_guide_seen", True)
            return {"seen": True}
        if route == "/api/settings/tone" and method == "POST":
            tone = self.body(1024).get("tone")
            if tone not in ("dark", "light", "system"):
                raise ValueError("Choose a supported appearance")
            store.set("workspace_tone", tone)
            return {"tone": tone}
        if route == "/api/setup" or route.startswith("/api/setup/"):
            setup = self.server.setup
            if route == "/api/setup/local" and method == "POST":
                local_url = store.setting(
                    "local_endpoint", "http://127.0.0.1:18767/v1"
                )
                if not local_url.startswith(
                    ("http://127.0.0.1:", "http://localhost:", "http://[::1]:")
                ):
                    raise PermissionError(
                        "The saved local endpoint must use a loopback address"
                    )
                conn.configure(local_url, self.server.local_key())
                return {"url": conn.credentials()[0]}
            if not setup.local():
                if route == "/api/setup" and method == "GET":
                    return {"local": False}
                raise PermissionError(
                    "Select your local engine to manage setup"
                )
            from evoninfer import adaptive, selfcheck

            if route == "/api/setup/reports":
                if method == "GET":
                    return selfcheck.summary(store, setup.status())
                if method == "POST":
                    if self.body(1024) != {}:
                        raise ValueError(
                            "Use Model setup to review custom choices."
                        )
                    return selfcheck.saved_preflight(store, conn)
            if route == "/api/setup/profiles":
                if method == "POST":
                    return setup.library.command(self.body(16384))
                if method == "GET":
                    setup.library.wake()
                    return setup.library.snapshot()
            if method == "GET" and route == "/api/setup":
                setup.library.wake()
                return {
                    "library_state": setup.library.snapshot(),
                    "local": True,
                    **setup_plan.overview(store),
                    "saved_choice": setup.saved_choice(),
                    "reports": store.setting(selfcheck.HISTORY, []),
                    "job": setup.status(),
                    "endpoint": conn.credentials()[0],
                }
            if method == "POST" and route == "/api/setup/weights":
                from evoninfer import weight_channels

                return weight_channels.update(store, self.body(1024))
            if method == "GET" and route == "/api/setup/job":
                return {"job": setup.status()}
            if method == "POST" and route == "/api/setup/selfcheck":
                return selfcheck.preflight(store, conn, self.body(8192))
            if method == "POST" and route == "/api/setup/calibrate":
                body = self.body(1024)
                if not isinstance(body, dict) or set(body) != {"suite"}:
                    raise ValueError("Select a calibration suite.")
                return {
                    "id": adaptive.calibrate(
                        store,
                        conn.credentials(),
                        self.server.runner,
                        body["suite"],
                    )
                }
            if method == "POST" and route == "/api/setup/adaptive":
                body = self.body(8192)
                if not isinstance(body, dict) or body.keys() - {
                    "choice",
                    "action",
                }:
                    raise ValueError("Choose a tuning operation")
                facts = setup_plan.overview(store)
                plan = setup_plan.review(store, conn, body.get("choice"), facts)
                if "action" in body:
                    adaptive.configure(store, body["action"])
                return adaptive.advise(store, conn, facts, plan)
            if method == "POST" and route == "/api/setup/review":
                return dict(
                    setup_plan.review(store, conn, self.body(8192)),
                    confirmation=secrets.token_hex(16),
                )
            if method == "POST" and route == "/api/setup/folder":
                from evoninfer.setup_runtime import choose_folder

                return {"folder": choose_folder()}
            if method == "POST" and route == "/api/setup/start":
                return self.start_operation(setup, setup.start, self.body(8192))
            if method == "POST" and route == "/api/setup/pause":
                return setup.pause(self.body(1024).get("id"))
            raise RequestError("Unknown setup operation", 404)
        if route == "/api/playground/session":
            return playground.session(
                self, store, conn.credentials()[0], method
            )
        if route == "/api/keys" or re.fullmatch(
            r"/api/keys/[0-9a-f]{16}", route
        ):
            url, _ = conn.credentials()
            if url != store.setting(
                "local_endpoint", "http://127.0.0.1:18767/v1"
            ):
                raise PermissionError(
                    "Select the local engine to manage application keys"
                )
            if method == "GET" and route == "/api/keys":
                return {"items": keys.catalog(store)}
            if method == "POST" and route == "/api/keys":
                return keys.issue(store, self.body(2048).get("name"))
            if method == "DELETE" and route != "/api/keys":
                keys.revoke(store, route.rsplit("/", 1)[1])
                return {"revoked": True}
            raise RequestError("Unsupported key operation", 405)
        if route == "/api/settings/material" and method == "POST":
            material = self.body(1024).get("material")
            if material not in ("system", "solid"):
                raise ValueError("Choose system or solid workspace controls")
            store.set("workspace_material", material)
            return {"material": material}
        if route == "/api/settings":
            if method == "GET":
                return {
                    **preferences.read(store),
                    "background": self.server.setup.service_policy(),
                    "material": store.setting("workspace_material", "system"),
                    "mode": store.setting("studio_mode", "bot"),
                    "workspace_guide_seen": store.setting(
                        "workspace_guide_seen"
                    ),
                    "tone": store.setting("workspace_tone", "dark"),
                    "defaults": preferences.defaults(),
                    "keys": keys.catalog(store)
                    if conn.credentials()[0]
                    == store.setting(
                        "local_endpoint", "http://127.0.0.1:18767/v1"
                    )
                    else [],
                    "key_managed": explicit_api_key() is not None,
                    "local_endpoint": store.setting(
                        "local_endpoint", "http://127.0.0.1:18767/v1"
                    ),
                }
            if method == "POST":
                return preferences.save(store, self.body(8192))
        if method == "POST" and route in (
            "/api/local-key",
            "/api/rotate-key",
            "/api/unload",
        ):
            url, _ = conn.credentials()
            if url != store.setting(
                "local_endpoint", "http://127.0.0.1:18767/v1"
            ) or not url.startswith(
                ("http://127.0.0.1:", "http://localhost:", "http://[::1]:")
            ):
                raise PermissionError(
                    "Connect to your local evoninfer engine first"
                )
            if route == "/api/local-key":
                return {"key": self.server.local_key()}
            if route == "/api/unload":
                return conn.request("/evoninfer/unload", "POST", {})
            secret = self.body(2048).get("key")
            result = conn.request(
                "/evoninfer/credential", "PUT", {"key": secret}
            )
            conn.configure(url, secret)
            return result
        if method == "GET" and route == "/api/workspace":
            return dict(
                url=conn.credentials()[0],
                datasets=datasets.catalog(store),
                runs=store.rows("runs"),
                allow_code=self.server.runner.allow_code,
                code_available=code_eval.runtime() is not None,
                version="0.9.0",
                build=client_build(),
            )
        if method == "GET" and route == "/api/diagnostics":
            try:
                details = {"online": True, **conn.request("/nano/diagnostics")}
                details.pop("verified_report_id", None)
                if self.server.setup.local():
                    proof = store.setting("setup_live_binding", {})
                    if proof and proof["runtime"] == details.get("runtime_id"):
                        details["verified_report_id"] = proof["report"]
                return details
            except ConnectionError as error:
                # Older OpenAI-compatible endpoints may omit evoninfer telemetry.
                try:
                    models = conn.request("/v1/models")
                except ConnectionError:
                    address, _ = conn.credentials()
                    from urllib.parse import urlsplit

                    if urlsplit(address).hostname in (
                        "localhost",
                        "127.0.0.1",
                        "::1",
                    ):
                        from evoninfer.hardware import sample

                        return {
                            "online": False,
                            "local_host": True,
                            "hardware": sample(),
                            "reason": str(error),
                        }
                    return {"online": False, "reason": str(error)}
                return {
                    "online": True,
                    "external": True,
                    "model": next(
                        (
                            m.get("id")
                            for m in models.get("data", [])
                            if isinstance(m, dict)
                        ),
                        None,
                    ),
                }
        if method == "POST" and route == "/api/connection":
            data = self.body(4096)
            url = data.get("url")
            if not isinstance(url, str):
                raise ValueError("Enter an inference server URL")
            old_url, old_key = conn.credentials()
            token = data.get("key") or (
                old_key if url.rstrip("/") == old_url else None
            )
            if not isinstance(token, str):
                raise ValueError("A new endpoint requires its own API key")
            candidate = Connection(url, token)
            candidate.request("/v1/models")
            conn.configure(url, token)
            return {"url": conn.credentials()[0]}
        if method == "GET" and route == "/api/activity":
            return conn.request("/nano/activity")
        if method == "GET" and route == "/api/traces":
            return conn.request("/nano/traces")
        if method == "GET" and re.fullmatch(
            r"/api/traces/req_[a-f0-9]{32}", route
        ):
            return conn.request(route.replace("/api/", "/nano/", 1))
        if method == "POST" and route == "/api/tracing":
            return conn.request("/nano/tracing", "PUT", self.body(1024))
        if method == "DELETE" and route == "/api/traces":
            return conn.request("/nano/traces", "DELETE")
        if route == "/api/datasets" and method == "POST":
            data = datasets.validate(self.body(512 * 1024))
            store.import_set(data)
            return {"id": data["id"]}
        if re.fullmatch(r"/api/datasets/[a-z0-9-]{1,64}", route):
            key = route.split("/")[-1]
            if method == "GET":
                return datasets.get(store, key)
            if method == "DELETE":
                if key in datasets.BUILTIN:
                    raise PermissionError("Built-in datasets are read-only")
                store.remove_set(key)
                return {"removed": key}
        if method == "POST" and route == "/api/runs":
            data = self.body(4096)
            conn.request("/v1/models")
            run = self.server.runner.start(
                data.get("dataset", ""),
                data.get("limit"),
                data.get("effort", "off"),
                connection=conn.credentials(),
                allow_code=data.get("allow_code", False),
            )
            return {"id": run}
        if re.fullmatch(r"/api/runs/[a-f0-9]{16}(/cancel)?", route):
            key = route.split("/")[3]
            if method == "POST" and route.endswith("/cancel"):
                self.server.runner.cancel(key)
                return {"requested": True}
            if method == "GET":
                return store.get("runs", key)
        raise RequestError("Unknown console endpoint", 404)


class StudioServer(LoopbackServer):
    """Run a UI and evaluation coordinator with per-instance launch tickets."""

    def __init__(self, port, url=None, allow_code=False):
        super().__init__(port, StudioHandler)
        self.store = Store()
        address = (
            url
            or configured_api_url()
            or self.store.setting("local_endpoint", "http://127.0.0.1:18767/v1")
        )
        if address.startswith("https://") and not explicit_api_key():
            raise ValueError(
                "Set a dedicated key for the remote inference endpoint"
            )
        self.connection = Connection(address, api_key())
        self.bot = Bot(self.store, self.connection, self.server_port)
        self.menu_key = None
        self.setup = Setup(self.store, self.connection)
        self.local_manager = Setup(self.store, local_connection(self.store))
        self.runner = Runs(
            self.store, *self.connection.credentials(), allow_code
        )
        self.sessions = Sessions(self.server_port)
        self.admin = secrets.token_urlsafe(36)
        self.instance = state_dir() / f"console-{self.server_port}.json"
        fd = os.open(
            self.instance,
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
            0o600,
        )
        with os.fdopen(fd, "w") as out:
            json.dump({"credential": self.admin}, out)

    @staticmethod
    def local_key():
        """Resolve the local owner even if Studio started with a remote credential."""
        if (configured_api_url() or "").startswith("https://"):
            return local_secret("api.key")
        return api_key()

    def launch_url(self):
        return (
            f"http://127.0.0.1:{self.server_port}/#ticket="
            + self.sessions.ticket()
        )

    def server_close(self):
        if hasattr(self, "bot"):
            self.bot.close()
        if hasattr(self, "local_manager"):
            self.local_manager.close()
        if hasattr(self, "setup"):
            self.setup.close()
        super().server_close()
        if hasattr(self, "instance"):
            with contextlib.suppress(OSError):
                self.instance.unlink()
