"""Resume pinned model files with a shared pool of HTTP connections."""

import errno
import http.client
import json
import os
import re
import stat
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import nullcontext
from email.utils import parsedate_to_datetime

DEFAULT_WORKERS = 4
MAX_WORKERS = 8
SPAN = 64 << 20
CHUNK = 1 << 20
CHECKPOINT = 8 << 20


def worker_count(value):
    """Validate the connection limit before opening any files or sockets."""
    if type(value) is not int or not 1 <= value <= MAX_WORKERS:
        raise ValueError(
            f"Choose between 1 and {MAX_WORKERS} download connections"
        )
    return value


def _sidecar(tmp, suffix):
    return tmp.with_name(tmp.name + suffix)


def _length(path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return 0


def _writable_payload(path):
    fd = os.open(
        path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600
    )
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        os.close(fd)
        raise ValueError(
            f"Choose a regular private staging file for {path.name}"
        )
    return fd


def _offsets(tmp, file):
    data = _sidecar(tmp, ".ranges")
    if not data.is_file():
        return None
    size = file["size"]
    try:
        record = json.loads(_sidecar(tmp, ".json").read_text())
        span, offsets = record["span"], record["offsets"]
        if (
            record["digest"] != file["digest"]
            or record["size"] != size
            or type(span) is not int
            or span <= 0
            or not isinstance(offsets, list)
            or len(offsets) != (size + span - 1) // span
        ):
            return None
        available = data.stat().st_size
        if available > size:
            return None
        for i, n in enumerate(offsets):
            start = i * span
            if type(n) is not int or not 0 <= n <= min(span, size - start):
                return None
            if n and start + n > available:
                return None
    except (FileNotFoundError, ValueError, TypeError, KeyError):
        return None
    return span, offsets


def saved_bytes(tmp, file):
    """Count checkpointed bytes, including contiguous partials from older builds."""
    if _sidecar(tmp, ".full").exists():
        return 0
    state = _offsets(tmp, file)
    if state is not None:
        return sum(state[1])
    size = _length(tmp)
    return size if size <= file["size"] else 0


def cleanup(tmp):
    """Remove the private staging files after publication or a failed digest."""
    for suffix in ("", ".ranges", ".json", ".json.new", ".full"):
        _sidecar(tmp, suffix).unlink(missing_ok=True)


def _retry_after(headers):
    value = headers.get("Retry-After", "") if headers else ""
    if value.isdecimal():
        return int(value)
    try:
        return max(0, parsedate_to_datetime(value).timestamp() - time.time())
    except (ValueError, TypeError, OverflowError):
        return 0


def _retry(operation, check, position=None, reduce_range=None):
    failures = 0
    while True:
        check()
        before = position() if position else None
        try:
            return operation()
        except InterruptedError:
            raise
        except (OSError, http.client.HTTPException) as exc:
            if isinstance(exc, OSError) and exc.errno in (
                errno.ENOSPC,
                errno.EROFS,
                errno.EACCES,
                errno.EIO,
                errno.ENODEV,
            ):
                raise ValueError(
                    "Cannot write the model library. Check the disk and resume."
                ) from exc
            detail = type(exc).__name__
            delay = 0
            if isinstance(exc, urllib.error.HTTPError):
                code = exc.code
                detail = f"HTTP {code}"
                delay = _retry_after(exc.headers)
                exc.close()
                if code not in (408, 425, 429) and code < 500:
                    raise ValueError(
                        f"Model source returned {detail}. Check the pinned snapshot and resume."
                    ) from exc
            if position and position() > before:
                failures = 0
            else:
                failures += 1
            if failures >= 4 or delay > 120:
                raise ValueError(
                    f"Download interrupted ({detail}). Resume to continue from the saved bytes."
                ) from exc
            if reduce_range:
                reduce_range()
            until = time.monotonic() + max(
                0.5 * 2 ** max(failures - 1, 0), delay
            )
            while (remaining := until - time.monotonic()) > 0:
                check()
                time.sleep(min(0.1, remaining))


def _open(url, start, end):
    if not isinstance(url, str):
        return url.open(start, end)
    headers = {
        "Accept-Encoding": "identity",
        "User-Agent": "evoninfer-setup/0.1",
    }
    if start is not None:
        headers["Range"] = f"bytes={start}-{end if end is not None else ''}"
    request = urllib.request.Request(url, headers=headers)
    origin = urllib.parse.urlsplit(url)
    endpoint = urllib.parse.urlsplit(
        os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    )
    if (
        origin.scheme == "https"
        and origin.netloc == endpoint.netloc
        and os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN", "").upper()
        not in ("1", "ON", "YES", "TRUE")
    ):
        token = os.environ.get("HF_TOKEN")
        if not token:
            try:
                from huggingface_hub import get_token
            except ImportError:
                pass
            else:
                token = get_token()
        if token:
            # Signed storage redirects authenticate with their URL. Keep the
            # Hub credential on the original HTTPS request only.
            request.add_unredirected_header("Authorization", "Bearer " + token)
    return urllib.request.urlopen(request, timeout=20)


def _end(response, start, stop, size):
    """Validate response geometry and return the exclusive payload end."""
    if (
        response.headers.get("Content-Encoding", "identity").lower()
        != "identity"
    ):
        raise ValueError(
            "The model source returned encoded bytes for a pinned file"
        )
    if response.status == 206:
        match = re.fullmatch(
            r"bytes (\d+)-(\d+)/(\d+)",
            response.headers.get("Content-Range", ""),
        )
        if (
            not match
            or int(match[1]) != start
            or int(match[3]) != size
            or not start <= int(match[2]) < stop
        ):
            raise ValueError(
                "The model mirror returned an invalid range. Retry the download."
            )
        stop = int(match[2]) + 1
    elif response.status != 200 or start or stop != size:
        raise ValueError("Unexpected model download response")
    length = response.headers.get("Content-Length")
    if length is not None and (
        not length.isdecimal() or int(length) != stop - start
    ):
        raise ValueError(
            "The model source returned a conflicting payload length"
        )
    return stop


def _requires_full(tmp):
    _sidecar(tmp, ".full").touch()
    raise ValueError(
        "The source requires a full download. Review the revised download size to continue."
    )


def _receive(response, start, stop, write, check):
    pos = start
    while pos < stop:
        check()
        block = response.read(min(CHUNK, stop - pos))
        if not block:
            raise OSError(
                "The response ended before the requested bytes arrived"
            )
        if len(block) > stop - pos:
            raise ValueError("The response exceeded its requested byte range")
        write(block)
        pos += len(block)
    if response.read(1):
        raise ValueError("The response exceeded its requested byte range")


def _stream(url, tmp, size, check, advance, streaming):
    marker = _sidecar(tmp, ".full")
    restart = marker.exists() or _length(tmp) > size
    with os.fdopen(_writable_payload(tmp), "r+b", buffering=0) as out:
        out.seek(0, os.SEEK_END)
        if size == 0:
            out.truncate(0)

        def write(block):
            nonlocal restart
            if restart:
                # Keep the old partial until the approved full transfer
                # actually delivers bytes. Never hold a second full copy.
                out.seek(0)
                out.truncate()
                for suffix in (".ranges", ".json", ".json.new", ".full"):
                    _sidecar(tmp, suffix).unlink(missing_ok=True)
                restart = False
            if out.write(block) != len(block):
                raise OSError(errno.EIO, "Incomplete model file write")
            advance(len(block))

        def receive():
            while (start := 0 if restart else out.tell()) < size:
                check()
                with _open(url, start if start else None, None) as response:
                    if response.status == 200 and start:
                        _requires_full(tmp)
                    end = _end(response, start, size, size)
                    with streaming():
                        _receive(response, start, end, write, check)

        _retry(receive, check, out.tell)
    return tmp


class _Ranges:
    """Keep one sparse payload and atomically checkpoint each range's safe prefix."""

    def __init__(self, tmp, file, state):
        self.tmp, self.file = tmp, file
        self.path = _sidecar(tmp, ".ranges")
        self.lock = threading.Lock()
        size = file["size"]
        if state is not None:
            self.span, self.offsets = state
        else:
            self.span = SPAN
            prefix = _length(tmp)
            if prefix > size:
                tmp.unlink()
                prefix = 0
            self.offsets = [
                min(self.span, max(0, prefix - start))
                for start in range(0, size, self.span)
            ]
            # Persist the map before moving a legacy prefix. A crash before
            # the rename leaves the contiguous staging file available.
            self.path.unlink(missing_ok=True)
            self._save()
            if tmp.exists():
                os.replace(tmp, self.path)
        self.fd = _writable_payload(self.path)

    def _save(self):
        new = _sidecar(self.tmp, ".json.new")
        new.unlink(missing_ok=True)
        with new.open("x") as output:
            json.dump(
                dict(
                    digest=self.file["digest"],
                    size=self.file["size"],
                    span=self.span,
                    offsets=self.offsets,
                ),
                output,
            )
            output.flush()
            os.fsync(output.fileno())
        os.replace(new, _sidecar(self.tmp, ".json"))

    def fetch(self, index, url, check, advance, streaming):
        base = index * self.span
        size = self.file["size"]
        stop = min(base + self.span, size)
        pos = base + self.offsets[index]
        window = self.span

        def reduce_range():
            nonlocal window
            window = max(min(self.span, CHUNK), window // 2)

        def checkpoint():
            if pos == base + self.offsets[index]:
                return
            with self.lock:
                os.fsync(self.fd)
                self.offsets[index] = pos - base
                self._save()

        def write(block):
            nonlocal pos
            if os.pwrite(self.fd, block, pos) != len(block):
                raise OSError(errno.EIO, "Incomplete model range write")
            pos += len(block)
            advance(len(block))
            if pos - base - self.offsets[index] >= CHECKPOINT:
                checkpoint()

        def receive():
            while pos < stop:
                check()
                requested = min(stop, pos + window)
                with _open(url, pos, requested - 1) as response:
                    if response.status == 200:
                        _requires_full(self.tmp)
                    end = _end(response, pos, requested, size)
                    with streaming():
                        _receive(response, pos, end, write, check)

        try:
            _retry(receive, check, lambda: pos, reduce_range)
        finally:
            checkpoint()


def download(
    pool, workers, url, tmp, file, check, advance, streaming=nullcontext
):
    """Return a complete staging path; the caller must verify its pinned digest."""
    size = file["size"]
    state = _offsets(tmp, file)
    saved = saved_bytes(tmp, file)
    if saved == size and size:
        complete = _sidecar(tmp, ".ranges") if state else tmp
        if not stat.S_ISREG(complete.lstat().st_mode):
            raise ValueError(
                "The completed staging file must be a regular file"
            )
        return complete
    if not _sidecar(tmp, ".full").exists() and (
        state or (workers > 1 and size > SPAN)
    ):

        def probe():
            with _open(url, 0, 0) as response:
                if response.status == 200:
                    return False
                _end(response, 0, 1, size)
                if len(response.read(2)) != 1:
                    raise ValueError(
                        "The model mirror returned an invalid range probe"
                    )
                return True

        if pool.submit(_retry, probe, check).result():
            ranges = _Ranges(tmp, file, state)
            pending = set()
            todo = iter(
                i
                for i, n in enumerate(ranges.offsets)
                if i * ranges.span + n < min((i + 1) * ranges.span, size)
            )
            stopped = threading.Event()

            def active():
                check()
                if stopped.is_set():
                    raise InterruptedError("Download stopped")

            try:
                while True:
                    while (
                        len(pending) < workers
                        and (i := next(todo, None)) is not None
                    ):
                        pending.add(
                            pool.submit(
                                ranges.fetch, i, url, active, advance, streaming
                            )
                        )
                    if not pending:
                        break
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
            finally:
                stopped.set()
                for future in pending:
                    future.cancel()
                wait(pending)
                os.close(ranges.fd)
            return ranges.path
        if saved:
            _requires_full(tmp)
        # An empty ranged payload has no bytes to preserve on a stream-only mirror.
        if state:
            cleanup(tmp)
    return pool.submit(
        _stream, url, tmp, size, check, advance, streaming
    ).result()
