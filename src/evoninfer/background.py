"""Run the local model API as an opt-in, per-user macOS launchd job."""

import contextlib
import fcntl
import hashlib
import json
import os
import plistlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from evoninfer import config

CTL = "/bin/launchctl"
FLAGS = {
    "--" + key.replace("_", "-")
    for key in (
        "port",
        "context",
        "slots",
        "max_tokens",
        "effort",
        "total_mib",
        "hot_mib",
        "disk_mib",
        "prefix_first_tokens",
        "metal_limit_mib",
        "idle_seconds",
    )
}


def _write(path, data):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def launch_spec(info, arguments, environment, store):
    """Persist only the verified runtime paths, CLI arguments and local owner override."""
    allowed = (
        "NANO_TARGET_DIR",
        "NANO_DRAFT_DIR",
        "EVONINFER_BUILD",
        "UV_PROJECT_ENVIRONMENT",
    )
    env = {k: environment[k] for k in allowed if environment.get(k)}
    return dict(
        command=info["command"],
        args=arguments,
        env=env,
        owner=environment.get("EVONINFER_API_KEY")
        or environment.get("NANOATTENTION_API_KEY"),
        revision=store.setting("engine_preferences", {}).get("revision", 0),
    )


class BackgroundService:
    """Serialize user intent across desktop windows, CLI invocations and login."""

    def __init__(self, store):
        self.store = store
        self.home = config.state_dir()
        self.label = (
            "app.evonwork.server."
            + hashlib.sha256(os.fsencode(self.home)).hexdigest()[:16]
        )
        self.domain = f"gui/{os.getuid()}"
        self.target = self.domain + "/" + self.label
        self.plist = (
            Path.home() / "Library" / "LaunchAgents" / (self.label + ".plist")
        )
        self.config = self.home / "server-launch.json"

    @contextlib.contextmanager
    def lock(self):
        fd = os.open(
            self.home / "service.lock",
            os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW,
            0o600,
        )
        with os.fdopen(fd, "rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def _ctl(self, *args):
        if sys.platform != "darwin":
            raise ValueError(
                "Background service requires a signed-in macOS user."
            )
        return subprocess.run(
            [CTL, *args], capture_output=True, text=True, timeout=12
        )

    def _job(self):
        result = self._ctl("print", self.target)
        if result.returncode:
            if (
                result.returncode in (3, 113)
                or "Could not find service" in result.stderr
            ):
                return None
            raise ValueError(
                "macOS could not inspect the background service: "
                + result.stderr.strip()[:180]
            )
        return result.stdout

    def status(self):
        enabled = bool(self.store.setting("background_enabled", False))
        installed = self.plist.is_file() if sys.platform == "darwin" else False
        job = self._job() if installed else None
        match = re.search(r"^\s*pid = (\d+)\s*$", job or "", re.M)
        last_exit = re.search(
            r"^\s*last exit code = (-?\d+)\s*$", job or "", re.M
        )
        return dict(
            last_exit=int(last_exit[1]) if last_exit else None,
            available=sys.platform == "darwin",
            enabled=enabled,
            installed=installed,
            loaded=job is not None,
            pid=int(match[1]) if match else None,
        )

    def remember(self, spec):
        _write(self.config, json.dumps(spec).encode())

    def restore_unverified(self, candidate, previous):
        """Roll back only an unsuccessful setup attempt that still owns the file."""
        with self.lock():
            if self.plist.is_file() or not self.config.is_file():
                return
            if json.loads(self.config.read_bytes()) != candidate:
                return
            if previous is None:
                self.config.unlink()
            else:
                self.remember(previous)

    def start(self, spec=None):
        """Install a single job and start it now. Never pass a bearer key to launchctl."""
        with self.lock():
            if sys.platform != "darwin":
                raise ValueError("Background service is available on macOS.")
            if self.plist.is_file() and self._job() is not None:
                if spec is not None and spec != json.loads(
                    self.config.read_bytes()
                ):
                    raise ValueError(
                        "Stop the current service before starting it with different options."
                    )
                return self.status()
            if spec is not None:
                self.remember(spec)
            if not self.config.is_file():
                raise ValueError(
                    "Complete Model setup before starting the background service."
                )
            saved = json.loads(self.config.read_bytes())
            exe = Path(saved["command"][0])
            if not exe.is_absolute() or not os.access(exe, os.X_OK):
                raise ValueError(
                    "The saved runtime moved. Open Model setup from the installed app."
                )
            if (
                str(exe).startswith("/Volumes/")
                and os.statvfs(exe).f_flag & os.ST_RDONLY
            ):
                raise ValueError(
                    "Install EvonWork in Applications before enabling its login service."
                )
            log = self.home / "background-server.log"
            os.close(
                os.open(
                    log,
                    os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_NOFOLLOW,
                    0o600,
                )
            )
            definition = dict(
                Label=self.label,
                ProgramArguments=[*saved["command"], "service", "run"],
                EnvironmentVariables={
                    "EVONINFER_HOME": str(self.home),
                    **{
                        k: v
                        for k, v in saved["env"].items()
                        if k == "UV_PROJECT_ENVIRONMENT"
                    },
                },
                RunAtLoad=True,
                KeepAlive={"SuccessfulExit": False},
                ThrottleInterval=10,
                StandardOutPath=str(log),
                StandardErrorPath=str(log),
                AssociatedBundleIdentifiers=["app.evoninfer.studio"],
            )
            _write(self.plist, plistlib.dumps(definition))
            result = self._ctl("bootstrap", self.domain, str(self.plist))
            if result.returncode and self._job() is None:
                self.plist.unlink(missing_ok=True)
                raise ValueError(
                    "macOS could not start the login service. Check Login Items & Extensions. "
                    + result.stderr.strip()[:180]
                )
            self.store.set("background_enabled", True)
            return self.status()

    def stop(self, *, disable=False):
        """Unregister the job so an intentional stop survives the next login."""
        with self.lock():
            if self._job() is not None:
                result = self._ctl("bootout", self.target)
                if result.returncode and self._job() is not None:
                    raise ValueError(
                        "macOS could not stop the background service: "
                        + result.stderr.strip()[:180]
                    )
            self.plist.unlink(missing_ok=True)
            if disable:
                self.store.set("background_enabled", False)
            return self.status()

    def run(self):
        """Read private launch inputs again on every process generation."""
        from evoninfer.cli import main

        saved = json.loads(self.config.read_bytes())
        env = saved["env"]
        os.environ.update(
            env, HF_HUB_OFFLINE="1", EVONINFER_SERVICE_MANAGED="1"
        )
        if saved.get("owner"):
            os.environ["EVONINFER_API_KEY"] = config.validate_secret(
                saved["owner"]
            )
        args = saved["args"]
        if (
            self.store.setting("engine_preferences", {}).get("revision", 0)
            != saved["revision"]
        ):
            args = [
                arg
                for i, arg in enumerate(args)
                if arg not in FLAGS and (i == 0 or args[i - 1] not in FLAGS)
            ]
        return main(["serve", *args])
