"""Bounded authenticated Qwen4 pre-user checkpoints for the private reader."""

import hashlib
import hmac
import json
import os
import stat
import time
from pathlib import Path

from evoninfer import config

MAX_AGE = 24 * 3600
MAX_ENTRIES = 8
MAX_ENTRY = 512 << 20


def _identity(path):
    info = path.stat()
    return (
        path.name,
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _private(path, directory=False):
    info = path.lstat()
    valid = stat.S_ISDIR if directory else stat.S_ISREG
    if (
        not valid(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_mode & 0o077
    ):
        raise ValueError("Expected private prefix storage")
    return info


class PrefixStore:
    """Persist complete sequence state, never a partially decoded conversation."""

    def __init__(
        self,
        binary,
        model,
        context,
        reader,
        budget,
        fused,
        join_tail=False,
        compact=False,
    ):
        self.root = config.state_dir() / "gguf-prefix-v1"
        self.root.mkdir(mode=0o700, exist_ok=True)
        _private(self.root, directory=True)
        self.secret = config.local_secret("prefix.key").encode()
        self.limit = min(budget, MAX_ENTRY * MAX_ENTRIES)
        binary, model = Path(binary), Path(model)
        shards = sorted(
            model.parent.glob(
                model.name.split("-00001-of-")[0] + "-*-of-*.gguf"
            )
        )
        if len(shards) != 2 or model != shards[0]:
            raise ValueError("Expected a pinned two-shard model")
        libs = sorted(binary.parent.glob("*.dylib")) + sorted(
            binary.parent.glob("*.so")
        )
        self.inputs = (binary, *libs, *shards)
        self.identity = [_identity(path) for path in self.inputs]
        self.profile = [
            context,
            reader.variant,
            reader.microbatch,
            fused,
            join_tail,
            compact,
        ]
        self.trim()

    def key(self, scope, request):
        """Bind the exact model, build, owner, user, system, tools and template."""
        if not (
            scope
            and request.get("evon_agent_anchor")
            and len(scope) == 3
            and scope[1] == "agent"
        ):
            return None
        if [m["role"] for m in request["messages"]] != ["system", "user"]:
            return None
        if self.identity != [_identity(path) for path in self.inputs]:
            return None
        raw = json.dumps(
            [
                self.identity,
                self.profile,
                scope[0],
                scope[2].hex(),
                request.get("tools"),
                request.get("tool_choice"),
                request["chat_template_kwargs"],
                request.get("response_format"),
            ],
            separators=(",", ":"),
        ).encode()
        return hmac.digest(self.secret, raw, "sha256").hex()

    def _mac(self, path, key):
        auth = hmac.new(
            self.secret, b"evon-state-v1\0" + key.encode(), "sha256"
        )
        with path.open("rb") as file:
            return hashlib.file_digest(file, lambda: auth).hexdigest()

    def trim(self, reserve=0):
        """Expire entries and retain the most recently used states within quota."""
        total = reserve
        count = int(bool(reserve))
        now = time.time()
        entries = []
        for path in self.root.glob("*.state"):
            info = _private(path)
            entries.append((info.st_mtime, info.st_size, path))
        for modified, size, path in sorted(entries, reverse=True):
            if (
                not 0 <= now - modified < MAX_AGE
                or not 0 < size <= MAX_ENTRY
                or count >= MAX_ENTRIES
                or total + size > self.limit
            ):
                path.unlink(missing_ok=True)
            else:
                count += 1
                total += size

    def save(self, key, source):
        """Publish only an atomically completed worker file."""
        if not source.exists():
            return 0
        source.chmod(0o600, follow_symlinks=False)
        size = _private(source).st_size
        if not 0 < size <= min(self.limit, MAX_ENTRY):
            return 0
        mac = self._mac(source, key)
        self.trim(size)
        os.replace(source, self.root / f"{key}.{mac}.state")
        return size

    def stage(self, key, destination):
        """Verify the exact inode used by the private slot restore endpoint."""
        self.trim()
        for path in self.root.glob(f"{key}.*.state"):
            os.link(path, destination, follow_symlinks=False)
            try:
                _private(destination)
                if hmac.compare_digest(
                    self._mac(destination, key), path.name.split(".")[1]
                ):
                    path.touch()
                    return path
                path.unlink(missing_ok=True)
            except BaseException:
                destination.unlink(missing_ok=True)
                raise
            destination.unlink()
        return None
