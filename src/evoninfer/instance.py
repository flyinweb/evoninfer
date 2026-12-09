"""Serialize local model ownership across ports, checkouts and user profiles."""

import contextlib
import fcntl
import hashlib
import os
import re
import stat
import subprocess
from pathlib import Path

from evoninfer import config


def native_owners(target):
    """Identify legacy nano sessions using the same resolved weights."""
    processes = subprocess.run(
        ["ps", "-ww", "-axo", "pid=,comm="],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    owners = []
    for line in processes.stdout.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2 or Path(parts[1]).name != "nano":
            continue
        pid, executable = parts
        command = subprocess.run(
            ["ps", "-ww", "-p", pid, "-o", "args="],
            capture_output=True,
            text=True,
            timeout=3,
        ).stdout.strip()
        prefix = executable + " session "
        if not command.startswith(prefix):
            continue
        arg = re.split(r"\s+--[a-z]", command[len(prefix) :], maxsplit=1)[0]
        if Path(arg).resolve() == target.resolve() or (
            Path(arg).name
            == target.name
            == config.MODEL_FILES["target"][0].split("/")[-1]
        ):
            owners.append(int(pid))
    return owners


@contextlib.contextmanager
def model_lease(target, *, name=config.MODEL, directory=Path("/tmp")):
    """Hold a kernel advisory lock, including while the native worker is idle."""
    digest = hashlib.sha256(name.encode()).hexdigest()[:32]
    path = directory / f"evoninfer-model-{digest}.lock"
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o644)
        os.fchmod(fd, 0o644)
    except FileExistsError:
        fd = os.open(path, flags)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Invalid model ownership file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(
                f"{name} already has an evoninfer owner on this machine. "
                "Connect to the running API in Settings."
            ) from None
        owners = native_owners(target)
        if owners:
            raise ValueError(
                f"{name} already has a native worker (PID {owners[0]}). "
                "Use the running API or stop its service before loading another copy."
            )
        yield
    finally:
        os.close(fd)
