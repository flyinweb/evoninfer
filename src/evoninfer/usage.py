"""Local, owner-visible connection counts and daily API usage by credential."""

import threading
from collections import Counter

from evoninfer.store import now_ms

DAY_MS = 86_400_000
PERIODS = (1, 7, 30)
COUNTS = ("requests", "errors", "input_tokens", "output_tokens")


class Usage:
    """Count open sockets in this listener and completed requests in SQLite."""

    def __init__(self, store):
        self.store = store
        self.lock = threading.Lock()
        self.connections = {}
        self.pruned_day = now_ms() // DAY_MS
        with self.store.connection() as db:
            db.execute(
                "DELETE FROM api_usage WHERE day < ?",
                (self.pruned_day - 29,),
            )

    def mark(self, connection, key_id=None, phase="connected"):
        with self.lock:
            self.connections[connection] = (key_id, phase)

    def close(self, connection):
        with self.lock:
            self.connections.pop(connection, None)

    def record(self, key_id, status, measurement):
        """Commit one aggregate for a completed /v1 request, even with tracing off."""
        stamp = now_ms()
        day = stamp // DAY_MS
        fallback = {"owner": "Owner key", "denied": "Unverified"}.get(
            key_id, "Revoked key"
        )
        with self.store.connection() as db:
            db.execute(
                """INSERT INTO api_usage
                   VALUES (?, ?, COALESCE((SELECT name FROM api_keys WHERE id = ?),
                       (SELECT label FROM api_usage WHERE key_id = ? ORDER BY day DESC LIMIT 1), ?),
                       1, ?, ?, ?, ?)
                   ON CONFLICT(day,key_id) DO UPDATE SET
                     requests=requests+1, errors=errors+excluded.errors,
                     input_tokens=input_tokens+excluded.input_tokens,
                     output_tokens=output_tokens+excluded.output_tokens,
                     last_used=max(last_used,excluded.last_used)""",
                (
                    day,
                    key_id,
                    key_id,
                    key_id,
                    fallback,
                    int(status >= 400),
                    measurement.get("input_tokens", 0),
                    measurement.get("output_tokens", 0),
                    stamp,
                ),
            )
            if day > self.pruned_day:
                db.execute("DELETE FROM api_usage WHERE day < ?", (day - 29,))
        with self.lock:
            self.pruned_day = max(self.pruned_day, day)

    def snapshot(self, days):
        """Return owner totals, issued and recently revoked keys, and live activity."""
        if days not in PERIODS:
            raise ValueError("Choose today, seven days or thirty days")
        today = now_ms() // DAY_MS
        with self.store.connection() as db:
            db.execute("BEGIN")
            labels = dict(db.execute("SELECT id,name FROM api_keys"))
            rows = db.execute(
                """SELECT key_id,max(label),sum(requests),sum(errors),sum(input_tokens),
                          sum(output_tokens),max(last_used)
                   FROM api_usage WHERE day BETWEEN ? AND ? GROUP BY key_id""",
                (today - days + 1, today),
            ).fetchall()
            # Read the chart and the period totals from the same SQLite snapshot.
            # A one-day summary (also polled by the menu bar) needs no series.
            daily = []
            if days > 1:
                start = today - days + 1
                daily = [
                    dict(start_ms=day * DAY_MS, keys=[], denied_requests=0)
                    for day in range(start, today + 1)
                ]
                for day, key, *counts, last in db.execute(
                    """SELECT day,key_id,requests,errors,input_tokens,output_tokens,last_used
                       FROM api_usage WHERE day BETWEEN ? AND ? ORDER BY day,key_id""",
                    (start, today),
                ):
                    bucket = daily[day - start]
                    if key == "denied":
                        bucket["denied_requests"] = counts[0]
                    else:
                        bucket["keys"].append(
                            dict(
                                id=key,
                                last_used=last,
                                **dict(zip(COUNTS, counts, strict=True)),
                            )
                        )
        labels["owner"] = "Owner key"
        with self.lock:
            visible = [
                (key, phase)
                for key, phase in self.connections.values()
                if phase != "management"
            ]
        per_key = Counter(key for key, _ in visible if key)
        phases = Counter(visible)
        live = Counter(phase for _, phase in visible)
        history = {key: (label, *values) for key, label, *values in rows}
        denied = history.pop("denied", ("", 0))[1]
        items = []
        totals = dict.fromkeys(COUNTS, 0)
        for key in labels.keys() | history.keys() | per_key.keys():
            old_label, *values, last = history.get(key, ("", 0, 0, 0, 0, None))
            counts = dict(zip(COUNTS, values, strict=True))
            for name in COUNTS:
                totals[name] += counts[name]
            items.append(
                dict(
                    id=key,
                    name=labels.get(key) or old_label or "Revoked key",
                    revoked=key not in labels,
                    open_connections=per_key[key],
                    generating=phases[key, "generating"],
                    queued=phases[key, "queued"],
                    last_used=last,
                    **counts,
                )
            )
        return dict(
            days=days,
            daily=daily,
            from_ms=(today - days + 1) * DAY_MS,
            as_of=now_ms(),
            open_connections=len(visible),
            generating=live["generating"],
            queued=live["queued"],
            denied_requests=denied,
            totals=totals,
            keys=sorted(
                items,
                key=lambda item: (-item["requests"], item["name"], item["id"]),
            ),
        )
