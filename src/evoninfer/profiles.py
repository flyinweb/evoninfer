"""Named local configurations and a resumable queue independent of engine ownership."""

import contextlib
import fcntl
import hashlib
import json
import os
import threading
import time
import uuid

from evoninfer import setup_plan, setup_transfers
from evoninfer.http import RequestError

KEY = "model_profiles_v1"
BUSY = ("queued", "running", "pausing", "cancelling")
LIMIT = 64


def empty():
    """Create an independent library for a new local installation."""
    return {"items": [], "downloads": [], "default": None}


def _identity(plan):
    """A different source, destination or pinned snapshot needs its own approval."""
    files = [
        (
            s["destination"],
            s["revision"],
            s["volume"],
            [(f["path"], f["digest"]) for f in s["files"]],
        )
        for s in plan["snapshots"]
    ]
    return hashlib.sha256(
        json.dumps([files, plan["choice"].get("source_folder")]).encode()
    ).hexdigest()


def _binding(choice):
    return {
        k: choice.get(k)
        for k in (
            "variant",
            "weight_release",
            "draft",
            "library",
            "source_folder",
        )
    }


def _find(items, key):
    for item in items:
        if item["id"] == key:
            return item
    raise RequestError("This item changed. Refresh Profiles.", 409)


def _name(value):
    if (
        not isinstance(value, str)
        or not 1 <= len(value.strip()) <= 64
        or not value.isprintable()
    ):
        raise ValueError(
            "Enter a profile name of 1 to 64 printable characters."
        )
    return value.strip()


class Library:
    """SQLite serializes edits. A separate file lock elects one transfer worker."""

    def __init__(self, setup):
        self.setup = setup
        self.store = setup.store
        self.guard = threading.Lock()
        self.thread = None

    @contextlib.contextmanager
    def edit(self):
        with self.store.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT value FROM settings WHERE key=?", (KEY,)
            ).fetchone()
            state = json.loads(row[0]) if row else empty()
            yield state
            db.execute(
                "INSERT OR REPLACE INTO settings VALUES (?,?)",
                (KEY, json.dumps(state, allow_nan=False)),
            )

    def read(self):
        return self.store.setting(KEY, empty())

    def snapshot(self):
        data = self.read()
        # Never expose staging directories, signed URLs or private receipts in progress.
        for job in data["downloads"]:
            for key in ("choice", "binding", "endpoint"):
                job.pop(key, None)
        return data

    def command(self, body):
        if not self.setup.local():
            raise PermissionError(
                "Select this Mac before managing local profiles."
            )
        action = body.get("action")
        if action in ("save", "prepare"):
            plan = setup_plan.review(
                self.store, self.setup.connection, body.get("choice")
            )
            approved = body.get("approved")
            if (
                plan["choice"]["intent"] == "verify"
                or body.get("token") != plan["profile_token"]
                or type(approved) is not int
                or approved < 0
                or (action == "prepare" and plan["download"] > approved)
            ):
                raise RequestError(
                    "Review these settings again before saving.", 409
                )
            if action == "prepare" and not plan["storage_ready"]:
                raise ValueError(
                    "Check the model library and available disk space."
                )
            name = _name(body.get("name"))
        elif action not in (
            "delete",
            "default",
            "pause",
            "resume",
            "cancel",
            "dismiss",
        ):
            raise ValueError("Unknown profile action.")
        with self.edit() as data:
            items, jobs = data["items"], data["downloads"]
            key = body.get("id")
            if action in ("pause", "cancel", "resume", "dismiss"):
                job = _find(jobs, key)
                state = job["state"]
                if action == "dismiss" and state in (
                    "ready",
                    "cancelled",
                    "failed",
                ):
                    jobs.remove(job)
                elif action == "resume" and state in ("paused", "failed"):
                    job.update(state="queued", detail="Waiting to resume")
                elif action in ("pause", "cancel") and state in (
                    "running",
                    "queued",
                    "paused",
                ):
                    job["state"] = (
                        ("pausing" if action == "pause" else "cancelling")
                        if state == "running"
                        else ("paused" if action == "pause" else "cancelled")
                    )
                else:
                    raise RequestError(
                        "The download changed. Refresh Downloads.", 409
                    )
            else:
                item = _find(items, key) if key else None
                if item and body.get("revision") != item["revision"]:
                    raise RequestError(
                        "This profile was edited elsewhere. Reopen it first.",
                        409,
                    )
                if action in ("delete", "default"):
                    if not item:
                        raise ValueError("Choose a saved profile.")
                    if action == "delete":
                        items.remove(item)
                        if data["default"] == key:
                            data["default"] = None
                    else:
                        if not item.get("verified"):
                            raise ValueError(
                                "Start and verify this profile before making it the default."
                            )
                        data["default"] = (
                            key if data["default"] != key else None
                        )
                else:
                    if any(
                        p != item and p["name"].casefold() == name.casefold()
                        for p in items
                    ):
                        raise ValueError("Choose a different profile name.")
                    if not item:
                        if len(items) >= LIMIT:
                            raise ValueError(
                                "Remove an unused profile before adding another."
                            )
                        item = dict(id=uuid.uuid4().hex, revision=0)
                        items.append(item)
                    choice = dict(plan["choice"], intent="serve")
                    if item.get("choice") != choice:
                        item.pop("verified", None)
                        if data["default"] == item["id"]:
                            data["default"] = None
                        if _binding(item.get("choice", {})) != _binding(choice):
                            item.pop("download", None)
                            item.pop("prepared", None)
                    item.update(
                        name=name,
                        choice=choice,
                        revision=item["revision"] + 1,
                        model="qwen4-35b-a3b",
                        budget=plan["budget"],
                        use_case=plan["use_case"],
                    )
                    if action == "prepare":
                        identity = _identity(plan)
                        job = next(
                            (
                                j
                                for j in jobs
                                if j["binding"] == identity
                                and j["state"] in ("running", "queued")
                            ),
                            None,
                        )
                        if not job:
                            if len(jobs) >= LIMIT:
                                raise ValueError(
                                    "Dismiss a finished download before adding another."
                                )
                            job = dict(
                                id=uuid.uuid4().hex,
                                state="queued",
                                name=name,
                                choice=plan["choice"],
                                endpoint=plan["endpoint"],
                                binding=identity,
                                approved=plan["download"],
                                workers=choice["download_workers"],
                                detail="Waiting to download",
                                transfer=setup_transfers.Meter(
                                    plan["snapshots"]
                                ).snapshot(),
                            )
                            jobs.append(job)
                        item["download"] = job["id"]
                        item["prepared"] = False
            result = item["id"] if action in ("save", "prepare") else None
        self.wake()
        return dict(library=self.snapshot(), saved=result)

    def verified(self, key, choice, result, fingerprint):
        with self.edit() as data:
            for item in data["items"]:
                if item["id"] == key and item["choice"] == choice:
                    item.update(
                        prepared=True,
                        verified=dict(
                            time=int(time.time()),
                            fingerprint=fingerprint,
                            ttft_ms=result.get("ttft_ms"),
                            peak_bytes=result.get("peak_bytes"),
                        ),
                    )

    def wake(self):
        with self.guard:
            if self.setup.closing.is_set() or (
                self.thread and self.thread.is_alive()
            ):
                return
            if not any(j["state"] in BUSY for j in self.read()["downloads"]):
                return
            self.thread = threading.Thread(target=self._work, daemon=True)
            self.thread.start()

    def _work(self):
        path = self.store.path.with_suffix(".downloads.lock")
        with os.fdopen(
            os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "r+b"
        ) as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            with self.edit() as data:
                for j in data["downloads"]:
                    if j["state"] in ("running", "pausing", "cancelling"):
                        j.update(
                            state="cancelled"
                            if j["state"] == "cancelling"
                            else "paused",
                            detail="Interrupted. Saved bytes are available to resume.",
                        )
            while not self.setup.closing.is_set():
                with self.edit() as data:
                    job = next(
                        (
                            j
                            for j in data["downloads"]
                            if j["state"] == "queued"
                        ),
                        None,
                    )
                    if not job:
                        break
                    job.update(state="running", detail="Checking files")
                self._download(job)
        # An enqueue may race the final empty check.
        with self.guard:
            self.thread = None
        self.wake()

    def _download(self, job):
        last_check = last_write = 0
        meter = None

        def check():
            nonlocal last_check
            if self.setup.closing.is_set():
                raise InterruptedError("Paused when EvonWork closed.")
            now = time.monotonic()
            if now - last_check > 0.15:
                last_check = now
                if (
                    _find(self.read()["downloads"], job["id"])["state"]
                    != "running"
                    or self.setup.connection.credentials()[0] != job["endpoint"]
                ):
                    raise InterruptedError(
                        "Transfer stopped. Partial files are retained."
                    )

        def report(stage, filename, *args):
            nonlocal last_write
            now = time.monotonic()
            if now - last_write >= 0.35:
                with self.edit() as data:
                    current = _find(data["downloads"], job["id"])
                    current.update(transfer=meter.snapshot(), detail=stage)
                last_write = now

        try:
            check()
            plan = setup_plan.review(
                self.store, self.setup.connection, job["choice"]
            )
            if (
                not plan["storage_ready"]
                or plan["download"] > job["approved"]
                or (_identity(plan) != job["binding"] and plan["download"])
            ):
                raise ValueError(
                    "The file plan changed. Review this profile again."
                )
            meter = setup_transfers.Meter(plan["snapshots"])
            setup_transfers.prepare(self.store, plan, check, report, meter)
            state, detail = (
                "ready",
                "Files verified. Switch manually when ready.",
            )
        except InterruptedError as error:
            state, detail = "paused", str(error)
        except Exception as error:
            state = "failed"
            detail = (
                str(error)[:350]
                if isinstance(error, ValueError)
                else "Transfer failed. Check the disk and network, then resume."
            )
        with self.edit() as data:
            current = _find(data["downloads"], job["id"])
            if current["state"] == "cancelling":
                state, detail = (
                    "cancelled",
                    "Cancelled. Existing files were kept.",
                )
            current.update(state=state, detail=detail)
            if meter:
                current["transfer"] = meter.snapshot(state)
            if state == "ready":
                for item in data["items"]:
                    if item.get("download") == job["id"]:
                        item["prepared"] = True
                notices = data.setdefault("notices", [])
                notices.append(
                    dict(id=job["id"], time=int(time.time()), name=job["name"])
                )
                del notices[:-32]
