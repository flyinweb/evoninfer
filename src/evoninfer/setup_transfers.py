"""File-level setup telemetry shared by foreground setup and the download queue."""

import json
import time
from collections import deque

from evoninfer import model_files, weight_install


def save_receipt(store, digest, signature):
    """Merge receipts from independent installs without losing a concurrent write."""
    with store.connection() as db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT value FROM settings WHERE key='setup_file_receipts'"
        ).fetchone()
        values = json.loads(row[0]) if row else {}
        values[digest] = signature
        db.execute(
            "INSERT OR REPLACE INTO settings VALUES ('setup_file_receipts', ?)",
            (json.dumps(values),),
        )


class Meter:
    """Count bytes written this run and average over a bounded monotonic window."""

    def __init__(self, snapshots):
        self.rows = {
            (i, f["path"]): dict(
                package=pack["name"],
                path=f["path"],
                size=f["size"],
                done=f.get("partial", 0),
                local=bool(f.get("source")),
                stage="Queued",
                connections=0,
            )
            for i, pack in enumerate(snapshots)
            for f in pack["files"]
        }
        self.received = 0
        self.samples = deque()
        self.last_data = None

    def observe(self, index, path, stage, done, delta, connections, local):
        row = self.rows[index, path]
        row.update(stage=stage, done=done, connections=connections, local=local)
        now = time.monotonic()
        if not self.samples and connections:
            self.samples.append((now, self.received))
        if delta:
            self.last_data = now
            self.received += delta
            if not self.samples or now - self.samples[-1][0] >= 0.5:
                self.samples.append((now, self.received))
        while self.samples and now - self.samples[0][0] > 9:
            self.samples.popleft()

    def snapshot(self, state="running"):
        now = time.monotonic()
        files = [r.copy() for r in self.rows.values()]
        if state != "running":
            for row in files:
                row["connections"] = 0
                if (
                    row["stage"] != "Verified"
                    and row["stage"] != "Integrity check failed"
                ):
                    row["stage"] = state.capitalize()
        active = sum(r["connections"] for r in files)
        remaining = sum(r["size"] - r["done"] for r in files if not r["local"])
        speed = None
        if active and self.samples and self.last_data is not None:
            start, before = self.samples[0]
            if now - start >= 1 and now - self.last_data < 6:
                speed = round((self.received - before) / (now - start)) or None
        return dict(
            files=files,
            connections=active,
            received=self.received,
            bytes_per_second=speed,
            sampled_at=time.time(),
            seconds_left=round(remaining / speed)
            if speed and remaining
            else None,
        )


def prepare(store, plan, check, report, meter):
    """Install exactly the reviewed snapshots, without acquiring the engine lock."""
    receipts = store.setting("setup_file_receipts", {})

    def save(digest, signature):
        receipts[digest] = signature
        save_receipt(store, digest, signature)

    folders, base = [], 0
    for index, snapshot in enumerate(plan["snapshots"]):

        def progress(stage, filename, amount, total, offset=base):
            report(stage, filename, offset + amount)

        def observe(*args, i=index):
            meter.observe(i, *args)

        install = (
            weight_install.prepare
            if snapshot.get("release")
            else model_files.prepare
        )
        folders.append(
            install(
                snapshot,
                receipts,
                save,
                check,
                progress,
                workers=plan["choice"]["download_workers"],
                observe=observe,
            )
        )
        base += snapshot["bytes"]
    return folders
