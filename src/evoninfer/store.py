"""Transactional, bounded local storage for settings, evaluations and timing."""

import contextlib
import json
import sqlite3
import time
from pathlib import Path

from evoninfer.config import state_dir

TRACE_LIMIT = 500
RUN_LIMIT = 100
DATASET_LIMIT = 100
SCHEMA = """
CREATE TABLE IF NOT EXISTS api_keys (id TEXT PRIMARY KEY, name TEXT NOT NULL, digest BLOB NOT NULL UNIQUE, created INTEGER NOT NULL, last_used INTEGER);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS api_usage (
 day INTEGER NOT NULL, key_id TEXT NOT NULL, label TEXT NOT NULL,
 requests INTEGER NOT NULL, errors INTEGER NOT NULL, input_tokens INTEGER NOT NULL,
 output_tokens INTEGER NOT NULL, last_used INTEGER NOT NULL, PRIMARY KEY(day,key_id)
);
CREATE TABLE IF NOT EXISTS traces (seq INTEGER PRIMARY KEY, id TEXT UNIQUE, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS datasets (id TEXT PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (seq INTEGER PRIMARY KEY, id TEXT UNIQUE, body TEXT NOT NULL);
"""


class Store:
    """Open short-lived connections so API, console, and CLI can share state."""

    def __init__(self, path: Path | None = None):
        self.path = path or state_dir() / "workspace.sqlite3"
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)

    @contextlib.contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                yield db
        finally:
            db.close()

    def setting(self, key, default=False):
        with self.connection() as db:
            row = db.execute(
                "SELECT value FROM settings WHERE key=?", (key,)
            ).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, key, value):
        with self.connection() as db:
            db.execute(
                "INSERT OR REPLACE INTO settings VALUES (?,?)",
                (key, json.dumps(value)),
            )

    def record(self, table, item):
        if table not in {"traces", "runs"}:
            raise ValueError("Unknown journal")
        limit = TRACE_LIMIT if table == "traces" else RUN_LIMIT
        with self.connection() as db:
            db.execute(
                f"INSERT INTO {table}(id,body) VALUES (?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body",
                (item["id"], json.dumps(item, allow_nan=False)),
            )
            db.execute(
                f"DELETE FROM {table} WHERE seq <= (SELECT seq FROM {table} ORDER BY seq DESC LIMIT 1 OFFSET ?)",
                (limit,),
            )

    def rows(self, table, limit=100):
        if table not in {"traces", "runs", "datasets"}:
            raise ValueError("Unknown journal")
        order = "id" if table == "datasets" else "seq DESC"
        with self.connection() as db:
            rows = db.execute(
                f"SELECT body FROM {table} ORDER BY {order} LIMIT ?", (limit,)
            ).fetchall()
        return [json.loads(row[0]) for row in rows]

    def get(self, table, key):
        if table not in {"traces", "runs", "datasets"}:
            raise ValueError("Unknown journal")
        with self.connection() as db:
            row = db.execute(
                f"SELECT body FROM {table} WHERE id=?", (key,)
            ).fetchone()
        if not row:
            raise KeyError(key)
        return json.loads(row[0])

    def import_set(self, data):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            if (
                db.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
                >= DATASET_LIMIT
            ):
                raise ValueError("Custom dataset limit reached (100)")
            try:
                db.execute(
                    "INSERT INTO datasets VALUES (?,?)",
                    (data["id"], json.dumps(data, ensure_ascii=False)),
                )
            except sqlite3.IntegrityError as error:
                raise FileExistsError(data["id"]) from error

    def remove_set(self, key):
        with self.connection() as db:
            if not db.execute(
                "DELETE FROM datasets WHERE id=?", (key,)
            ).rowcount:
                raise KeyError(key)

    def clear_traces(self):
        with self.connection() as db:
            db.execute("DELETE FROM traces")


def now_ms() -> int:
    """Return Unix time in milliseconds for browser and CLI timelines."""
    return int(time.time() * 1000)
