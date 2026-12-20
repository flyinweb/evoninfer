"""Coordinate one owner-approved, resumable local setup across Studio clients."""

import contextlib
import fcntl
import json
import os
import signal
import subprocess
import threading
import time
import uuid
from urllib.error import HTTPError
from urllib.parse import urlsplit

from evoninfer import (
    adaptive,
    config,
    model_files,
    preferences,
    selfcheck,
    setup_plan,
    startup,
)
from evoninfer import setup_runtime as runtime
from evoninfer.background import BackgroundService, launch_spec
from evoninfer.connection import Connection
from evoninfer.http import RequestError


def local_connection(store):
    """Resolve the Mac owner's endpoint without using a selected remote service."""
    url = store.setting(
        "local_endpoint", f"http://127.0.0.1:{config.API_PORT}/v1"
    )
    parts = urlsplit(url)
    if parts.scheme != "http" or parts.hostname not in (
        "127.0.0.1",
        "localhost",
        "::1",
    ):
        raise ValueError("The saved local connection must use loopback.")
    key = (
        config.local_secret("api.key")
        if (config.configured_api_url() or "").startswith("https://")
        else config.api_key()
    )
    return Connection(url, key)


def request_stop(conn, runtime_id):
    """Ask the actual model owner to close admission if the model is idle."""
    try:
        with conn.open(
            "/nano/stop", "POST", {"runtime_id": runtime_id}, timeout=4
        ) as res:
            return json.load(res)
    except HTTPError as exc:
        with exc:
            error = json.loads(exc.read(16384))
        raise RequestError(
            error.get("error", {}).get("message", "Cannot stop the engine."),
            exc.code,
        ) from exc


def stop_managed(service, *, disable=False):
    """Gracefully stop an online managed model or remove a recovering login job."""
    if service.status()["installed"]:
        conn = local_connection(service.store)
        try:
            current = conn.request("/nano/diagnostics", timeout=2)
        except ConnectionError:
            current = {}
        if current.get("background_service"):
            request_stop(conn, current["runtime_id"])
    return service.stop(disable=disable)


class Setup:
    """Serialize setup across processes while preserving the current model owner."""

    def __init__(self, store, connection):
        self.store, self.connection = store, connection
        self.closing = threading.Event()
        self.thread = self.process = self.lifeline = None
        self.mutex = threading.Lock()
        self.lock_path = config.state_dir() / "setup.lock"
        self.background = BackgroundService(store)
        self.launch_spec = None

    def local(self):
        url = self.connection.credentials()[0]
        parsed = urlsplit(url)
        return (
            parsed.scheme == "http"
            and parsed.hostname in ("localhost", "127.0.0.1", "::1")
            and url
            == self.store.setting(
                "local_endpoint", f"http://127.0.0.1:{config.API_PORT}/v1"
            )
        )

    def _lock(self):
        file = os.fdopen(
            os.open(
                self.lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
            ),
            "r+b",
        )
        try:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            file.close()
            raise
        return file

    def status(self):
        job = self.store.setting("setup_job", None)
        if job and job["state"] == "running":
            try:
                with self._lock():
                    fresh = self.store.setting("setup_job", None)
                    if fresh and fresh["state"] == "running":
                        fresh.update(
                            state="paused",
                            stage="Interrupted",
                            detail="Reopen the review to resume verified files.",
                        )
                        if fresh["choice"]["intent"] == "serve":
                            fresh["diagnostic"] = startup.diagnostic(
                                13, fresh["choice"]
                            )
                            self.store.set(
                                "server_start",
                                {
                                    "state": "failed",
                                    "diagnostic": fresh["diagnostic"],
                                },
                            )
                        self.store.set("setup_job", fresh)
                    job = fresh
            except BlockingIOError:
                pass
        return job

    def restart(self, value):
        """Apply only the saved local profile and verify the replacement runtime."""
        current = self.connection.credentials()
        if not self.local():
            raise PermissionError("Select the local engine to restart it")
        rid = value.get("runtime_id")
        if not isinstance(rid, str) or not rid:
            raise ValueError("Refresh Settings to identify the running engine")
        try:
            lock = self._lock()
        except BlockingIOError as error:
            raise RequestError(
                "Local setup is busy. Try again when it finishes.", 409
            ) from error
        with lock:
            saved = preferences.read(self.store)
            if (
                type(value.get("revision")) is not int
                or value["revision"] != saved["revision"]
            ):
                raise RequestError(
                    "Settings changed. Refresh before restarting.", 409
                )
            profile = saved["profile"]
            target = f"http://127.0.0.1:{profile['port']}/v1"
            try:
                with self.connection.open(
                    "/nano/restart",
                    "POST",
                    {"runtime_id": rid, "profile": profile},
                    expected=current[0],
                    timeout=90,
                ) as response:
                    result = json.loads(response.read(16384))
            except HTTPError as error:
                with error:
                    body = json.loads(error.read(16384))
                raise RequestError(
                    body.get("error", {}).get(
                        "message", "Engine restart failed"
                    ),
                    error.code,
                ) from error
            if (
                result.get("endpoint") != target
                or not result.get("runtime_id")
                or result["runtime_id"] == rid
            ):
                raise ConnectionError(
                    "Unexpected restart receipt from the local engine"
                )
            fresh = Connection(target, current[1]).request(
                "/nano/diagnostics", timeout=15
            )
            if fresh["runtime_id"] != result["runtime_id"] or any(
                fresh.get("engine_profile", {}).get(k) != v
                for k, v in profile.items()
            ):
                raise ConnectionError(
                    "The restarted engine has not confirmed the saved settings"
                )
            if self.connection.credentials() == current:
                self.connection.configure(target, current[1])
            return {
                "runtime_id": fresh["runtime_id"],
                "context": fresh["context"],
                "endpoint": target,
            }

    def set_background(self, enabled):
        """Set the launch policy. Enabling applies at the next start."""
        if not self.local():
            raise PermissionError(
                "Select the local engine to change its service policy."
            )
        if (
            type(enabled) is not bool
            or not self.background.status()["available"]
        ):
            raise ValueError("Choose a background service setting on macOS.")
        with self._lock():
            if not enabled:
                status = stop_managed(self.background, disable=True)
                self.store.set("server_start", None)
                return status
            self.store.set("background_enabled", True)
            return self.background.status()

    def stop_local(self, runtime_id):
        """Stop only the displayed local runtime, or cancel its pending recovery."""
        if not self.local():
            raise PermissionError("Select the local engine to stop it.")
        with self._lock():
            conn = self.connection
            if runtime_id:
                request_stop(conn, runtime_id)
                if self.background.status()["installed"]:
                    self.background.stop()
            elif self.background.status()["installed"]:
                stop_managed(self.background)
            else:
                return {"stopping": False}
            self.store.set("server_start", None)
            return {"stopping": True}

    def service_policy(self):
        """Allow diagnostics and Settings to open even if launchctl is unavailable."""
        try:
            return self.background.status()
        except (OSError, ValueError, subprocess.SubprocessError):
            return dict(
                available=False,
                enabled=self.store.setting("background_enabled", False),
                installed=self.background.plist.is_file(),
                loaded=False,
                inspection_failed=True,
            )

    def startup_status(self, policy, online):
        """Reconcile launchd acceptance with an authenticated readiness probe."""
        current = self.store.setting("server_start", None)
        if (
            current
            and current.get("state") == "starting"
            and not current.get("background")
        ):
            self.status()  # Recover interrupted foreground jobs under the setup lock.
            current = self.store.setting("server_start", None)
        if (
            current
            and current["state"] == "starting"
            and not current.get("background")
        ):
            return current
        if online:
            if not current:
                return None
            updated = None
        elif current and current["state"] != "starting":
            return current
        elif policy.get("inspection_failed"):
            updated = dict(state="failed", diagnostic=startup.diagnostic(12))
        elif not current and not policy.get("loaded"):
            return None
        elif startup.background_exited(policy):
            updated = dict(
                state="failed",
                diagnostic=startup.diagnostic(
                    12, exit_code=policy.get("last_exit")
                ),
            )
        elif not current:
            # A login or launchd recovery may have started outside the console.
            updated = dict(
                state="starting", background=True, started=int(time.time())
            )
        elif time.time() - current["started"] >= startup.TIMEOUT:
            updated = dict(state="failed", diagnostic=startup.diagnostic(11))
        else:
            return current
        try:
            with self._lock():
                if self.store.setting("server_start", None) == current:
                    self.store.set("server_start", updated)
                return self.store.setting("server_start", None)
        except BlockingIOError:
            return current

    def _review_required(self, reason, plan=None):
        plan = plan or {}
        diagnostic = startup.diagnostic(
            reason, plan.get("choice"), budget=plan.get("budget")
        )
        with self._lock():
            self.store.set(
                "server_start", dict(state="review", diagnostic=diagnostic)
            )
        return {"review_required": True, "diagnostic": diagnostic}

    def saved_choice(self):
        """Reopen exactly the profile quick start tried, including saved edits."""
        previous = self.store.setting("setup_last_ready", {}) or {}
        choice = previous.get("choice")
        if not choice or choice.get("intent") != "serve":
            return None
        profile = preferences.read(self.store)["profile"]
        return choice | {
            k: profile[k] for k in ("context", "slots", "total_mib")
        }

    def start_saved(self):
        """Start verified local weights, or return the setup review when choices are needed."""
        if not self.local():
            raise PermissionError("Select the local engine to start it")
        background = self.service_policy()
        if background.get("inspection_failed"):
            raise startup.Failure(12)
        if background["enabled"] and self.background.config.is_file():
            with self._lock():
                try:
                    policy = self.background.start()
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    raise startup.Failure(12) from exc
                self.store.set(
                    "server_start",
                    dict(
                        state="starting",
                        background=True,
                        started=int(time.time()),
                    ),
                )
                return {"background": policy}
        previous = self.store.setting("setup_last_ready", {}) or {}
        choice = self.saved_choice()
        if not choice:
            return self._review_required(1)
        try:
            plan = setup_plan.review(self.store, self.connection, choice)
        except ValueError as exc:
            return self._review_required(
                getattr(exc, "reason", 3), dict(choice=choice)
            )
        verified_trial = bool(
            previous.get("launch_fingerprint")
            and previous["launch_fingerprint"] == plan.get("launch_fingerprint")
        )
        if plan["blocks"]:
            return self._review_required(
                (plan.get("block_reasons") or [3])[0], plan
            )
        if plan["download"]:
            return self._review_required(2, plan)
        if plan["experimental"] and not verified_trial:
            return self._review_required(3, plan)
        if runtime.installation()["dependencies"]:
            return self._review_required(4, plan)
        request = {"choice": plan["choice"], "token": plan["token"]}
        if plan["experimental"]:
            request["accept_trial"] = True
        return self.start(request)

    def start(self, value):
        """Replan under lock before any download, install or inference request."""
        if not self.local():
            raise PermissionError("Select the local engine to use setup")
        choice, token = value.get("choice"), value.get("token")
        if not isinstance(choice, dict) or not isinstance(token, str):
            raise ValueError("Review the selected configuration first")
        confirmation = value.get("confirmation")
        if confirmation is not None and (
            not isinstance(confirmation, str)
            or len(confirmation) != 32
            or not all(c in "0123456789abcdef" for c in confirmation)
        ):
            raise ValueError("Invalid setup confirmation")
        try:
            lock = self._lock()
        except BlockingIOError:
            job = self.store.setting("setup_job", {})
            if job.get("token") == token and job.get("state") == "running":
                return job
            raise BlockingIOError(
                "Another setup is running. Open its progress before starting a different configuration."
            ) from None
        try:
            previous = self.store.setting("setup_job", {})
            if confirmation and previous.get("confirmation") == confirmation:
                if (
                    previous.get("token") != token
                    or previous.get("choice") != choice
                ):
                    raise BlockingIOError(
                        "This confirmation belongs to another review"
                    )
                lock.close()
                return previous
            plan = setup_plan.review(self.store, self.connection, choice)
            if plan["token"] != token:
                raise BlockingIOError(
                    "The files or settings changed. Review the updated totals and confirm again."
                )
            if plan["blocks"]:
                raise startup.Failure(
                    (plan.get("block_reasons") or [3])[0], plan["blocks"][0]
                )
            if plan["experimental"] and value.get("accept_trial") is not True:
                raise ValueError(
                    "Select the local trial acknowledgment before starting."
                )
            job = dict(
                id=uuid.uuid4().hex,
                confirmation=confirmation,
                state="running",
                stage="Starting",
                detail="",
                choice=plan["choice"],
                token=token,
                completed=0,
                total=sum(p["bytes"] for p in plan["snapshots"]),
                started=int(time.time()),
            )
            self.store.set("setup_job", job)
            if plan["choice"]["intent"] == "serve":
                self.store.set(
                    "server_start",
                    dict(state="starting", started=job["started"]),
                )
            thread = threading.Thread(
                target=self._run,
                args=(
                    lock,
                    dict(job),
                    plan,
                    Connection(*self.connection.credentials()),
                ),
                daemon=True,
            )
            with self.mutex:
                if self.closing.is_set():
                    raise ValueError("Studio is closing")
                self.thread = thread
                thread.start()
        except BaseException:
            lock.close()
            raise
        return job

    def pause(self, job_id):
        job = self.status()
        if not job or job["id"] != job_id or job["state"] != "running":
            raise BlockingIOError("The setup operation has changed")
        self.store.set("setup_pause_id", job_id)
        return {"requested": True}

    def _run(self, lock, job, plan, conn):
        last_check = last_update = 0.0
        launched = None
        previous_service = None
        phase = None

        def check():
            nonlocal last_check
            if self.closing.is_set():
                raise InterruptedError(
                    "Studio closed. Verified files are available to resume."
                )
            now = time.monotonic()
            if now - last_check >= 0.15:
                last_check = now
                if (
                    self.store.setting("setup_pause_id") == job["id"]
                    or self.connection.credentials()[0] != plan["endpoint"]
                ):
                    raise InterruptedError(
                        "Setup paused. Verified files and partial downloads are retained."
                    )

        def report(stage, detail, completed=None, total=None):
            nonlocal last_update, phase
            phase = stage
            now = time.monotonic()
            transfer_stages = ("Downloading", "Verifying", "Verified")
            if now - last_update < 0.35 and (
                (stage, detail) == (job["stage"], job["detail"])
                or (
                    stage in transfer_stages
                    and job["stage"] in transfer_stages
                    and completed != job["total"]
                )
            ):
                return
            job.update(stage=stage, detail=detail)
            if completed is not None:
                job["completed"] = completed
            self.store.set("setup_job", job)
            last_update = now

        try:
            with lock:
                try:
                    choice = plan["choice"]
                    receipts = self.store.setting("setup_file_receipts", {})

                    def save(digest, signature):
                        receipts[digest] = signature
                        self.store.set("setup_file_receipts", receipts)

                    folders, base = [], 0
                    for snapshot in plan["snapshots"]:

                        def progress(
                            stage, filename, amount, total, offset=base
                        ):
                            report(stage, filename, offset + amount)

                        from evoninfer import weight_install

                        prepare = (
                            weight_install.prepare
                            if snapshot.get("release")
                            else model_files.prepare
                        )
                        folders.append(
                            prepare(
                                snapshot,
                                receipts,
                                save,
                                check,
                                progress,
                                workers=choice["download_workers"],
                            )
                        )
                        base += snapshot["bytes"]
                    check()
                    job["completed"] = base
                    if choice["intent"] == "serve":
                        if runtime.occupied(
                            urlsplit(plan["endpoint"]).port or 80
                        ):
                            raise startup.Failure(
                                7,
                                "The API port became occupied. Select Test running engine.",
                            )
                        report(
                            "Starting engine",
                            "Loading the model, testing streaming and tool calls, then saving a local report.",
                        )
                        if (
                            self.store.setting("background_enabled", False)
                            and self.background.config.is_file()
                        ):
                            previous_service = json.loads(
                                self.background.config.read_bytes()
                            )
                        launched = self._launch(
                            plan, folders, conn.credentials()[1]
                        )
                        deadline = time.monotonic() + startup.TIMEOUT
                        next_probe = 0
                        while time.monotonic() < deadline:
                            check()
                            if launched is self.background:
                                if time.monotonic() >= next_probe:
                                    next_probe = time.monotonic() + 2
                                    policy = self.background.status()
                                    if startup.background_exited(policy):
                                        raise startup.Failure(
                                            12,
                                            exit_code=policy.get("last_exit"),
                                        )
                            else:
                                code = launched.poll()
                                if code is not None:
                                    raise startup.Failure(10, exit_code=code)
                            try:
                                conn.request("/v1/models", timeout=1)
                                break
                            except ConnectionError as exc:
                                if getattr(exc.__cause__, "code", None) in (
                                    401,
                                    403,
                                ):
                                    raise startup.Failure(21) from exc
                                time.sleep(0.25)
                        else:
                            raise startup.Failure(11)
                    if choice["intent"] != "download":
                        check()
                        phase = "Checking engine"
                        checked = (
                            selfcheck.startup_result(conn, self.store)
                            if launched
                            else None
                        )
                        job["result"] = checked or runtime.verify(
                            conn, self.store, check, report
                        )
                        check()
                        if (
                            plan.get("archive")
                            and choice["intent"] == "serve"
                            and not job["result"].get("archive_hits")
                        ):
                            raise ValueError(
                                "The requested archive recorded no Metal hits during verification"
                            )
                        if launched:
                            phase = "Saving startup report"
                            job["selfcheck"] = selfcheck.record(
                                self.store, plan, job=job, phase=phase
                            )
                            if job["selfcheck"]["status"] == "fail":
                                raise ValueError(
                                    "Startup checks failed. Review the local report."
                                )
                            check()
                        if (
                            launched
                            and launched is not self.background
                            and self.launch_spec
                        ):
                            self.background.remember(self.launch_spec)
                        if choice["intent"] == "serve":
                            self.store.set(
                                "setup_last_ready",
                                dict(
                                    choice=choice,
                                    report_id=job["selfcheck"]["id"],
                                    endpoint=plan["endpoint"],
                                    result=job["result"],
                                    build_id=adaptive.safe_build_id(),
                                    time=int(time.time()),
                                    settings_revision=plan["settings_revision"],
                                    launch_fingerprint=plan[
                                        "launch_fingerprint"
                                    ],
                                ),
                            )
                    job.update(
                        state="ready",
                        stage="Files ready"
                        if choice["intent"] == "download"
                        else "Engine ready",
                        detail="All selected files passed integrity checks."
                        if choice["intent"] == "download"
                        else "Streaming and agent checks passed.",
                    )
                except InterruptedError as exc:
                    job.update(state="paused", stage="Paused", detail=str(exc))
                except Exception as exc:
                    message = (
                        str(exc)
                        if isinstance(
                            exc, (ValueError, ConnectionError, OSError)
                        )
                        else "Setup could not finish. Review the configuration and retry."
                    )
                    job.update(
                        state="failed",
                        stage="Setup needs attention",
                        detail=message[:450],
                        diagnostic=startup.failure(exc, phase, plan),
                    )
                finally:
                    if launched and job["state"] != "ready":
                        try:
                            if launched is self.background:
                                if not self.closing.is_set():
                                    self.background.stop()
                                    self.background.restore_unverified(
                                        self.launch_spec, previous_service
                                    )
                            else:
                                self._stop(launched)
                        except (
                            OSError,
                            ValueError,
                            subprocess.SubprocessError,
                        ):
                            # A cleanup error must not strand a failed job in "Starting".
                            job["detail"] += (
                                " Check that the previous service stopped before retrying."
                            )
                    if job["state"] == "failed" or (
                        job["state"] == "ready" and "selfcheck" not in job
                    ):
                        try:
                            job["selfcheck"] = selfcheck.record(
                                self.store, plan, job=job, phase=phase
                            )
                        except Exception:
                            job["report_unavailable"] = True
                    self.store.set("setup_job", job)
                    if choice["intent"] == "serve":
                        self.store.set(
                            "server_start",
                            dict(state="failed", diagnostic=job["diagnostic"])
                            if job["state"] == "failed"
                            else None,
                        )
        finally:
            lock.close()

    def _launch(self, plan, folders, key):
        info = runtime.installation()
        from evoninfer.paged_model import LONG_BATCHES, MINIMUM

        c = plan["choice"]
        paged = c["variant"] in MINIMUM
        if not (info.get("gguf_available") if paged else info["available"]):
            raise startup.Failure(4, "The local engine runtime is unavailable")
        args = [
            *info["command"],
            "serve",
            "--port",
            str(urlsplit(plan["endpoint"]).port or 80),
            "--context",
            str(c["context"]),
            "--slots",
            str(c["slots"]),
            "--max-tokens",
            str(plan["max_tokens"]),
            "--total-mib",
            str(c["total_mib"]),
        ]
        if plan.get("engine_provider"):
            args.extend(["--engine-provider", plan["engine_provider"]])
        if "prefix_first_tokens" in c:
            args.extend(
                ["--prefix-first-tokens", str(c["prefix_first_tokens"])]
            )
        if paged:
            args.extend(
                ["--gguf", str(folders[0]), "--gguf-variant", c["variant"]]
            )
            if c.get("weight_release"):
                args.extend(["--gguf-release", c["weight_release"]])
            if "prompt_batch" in c:
                args.extend(["--gguf-prompt-batch", str(c["prompt_batch"])])
            if c["kernel"] == "cpu":
                args.append("--gguf-cpu")
            elif c["kernel"] == "recirculation":
                args.append("--gguf-recirculation")
            elif c["kernel"] in ("standard", "compact", *LONG_BATCHES):
                args.extend(["--gguf-prefill", c["kernel"]])
            if c["draft"]:
                args.extend(["--gguf-draft", str(folders[1])])
        if c.get("agent_profile", "default") == "throughput":
            args.extend(["--agent-profile", "throughput"])
        env = os.environ.copy()
        env.pop("EVONINFER_QWEN4_M2MAX_BUNDLE", None)
        if plan.get("archive"):
            args.extend(["--qwen4-m2max-bundle", plan["archive"]["path"]])
        env.update(info["env"], NANO_TARGET_DIR=str(folders[0]))
        if (config.configured_api_url() or "").startswith("https://"):
            env.pop("EVONINFER_API_KEY", None)
            env.pop("NANOATTENTION_API_KEY", None)
        elif key != config.api_key():
            env["EVONINFER_API_KEY"] = key
        if c["draft"]:
            env["NANO_DRAFT_DIR"] = str(folders[1])
        else:
            args.append("--no-draft")
        self.launch_spec = launch_spec(
            info, args[len(info["command"]) + 1 :], env, self.store
        )
        if self.background.status()["enabled"]:
            try:
                self.background.start(self.launch_spec)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                raise startup.Failure(12) from exc
            return self.background
        log = config.state_dir() / "setup-engine.log"
        with self.mutex:
            if self.closing.is_set():
                raise InterruptedError("Studio is closing")
            with os.fdopen(
                os.open(
                    log,
                    os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW,
                    0o600,
                ),
                "w",
            ) as out:
                read_fd, write_fd = os.pipe()
                env["EVONINFER_SETUP_LIFELINE_FD"] = str(read_fd)
                try:
                    self.process = subprocess.Popen(
                        args,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=out,
                        stderr=out,
                        start_new_session=True,
                        pass_fds=(read_fd,),
                    )
                except BaseException:
                    os.close(write_fd)
                    raise
                finally:
                    os.close(read_fd)
                if self.lifeline is not None:
                    os.close(self.lifeline)
                self.lifeline = write_fd
            return self.process

    def _stop(self, process):
        with self.mutex:
            if self.process is process and self.lifeline is not None:
                os.close(self.lifeline)
                self.lifeline = None
        if process.poll() is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(8)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()

    def close(self):
        """Release only the engine launched by this Studio."""
        self.closing.set()
        with self.mutex:
            process, thread = self.process, self.thread
        if process:
            self._stop(process)
        if thread:
            thread.join(timeout=2)
