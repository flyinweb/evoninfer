"""Issue high-entropy, individually revocable keys for inference clients."""

import hashlib
import re
import secrets

from evoninfer.store import now_ms

ID = re.compile(r"[0-9a-f]{16}")
FORMAT = re.compile(r"evk_[A-Za-z0-9_-]{43}")
LIMIT = 64


def issue(store, name):
    """Return the secret once and store only its SHA-256 digest."""
    if (
        not isinstance(name, str)
        or not 1 <= len(name.strip()) <= 64
        or not name.strip().isprintable()
    ):
        raise ValueError(
            "Enter a printable key name between 1 and 64 characters"
        )
    secret = "evk_" + secrets.token_urlsafe(32)
    key_id = secrets.token_hex(8)
    created = now_ms()
    with store.connection() as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT count(*) FROM api_keys").fetchone()[0] >= LIMIT:
            raise ValueError(
                "Revoke an unused application key before adding another"
            )
        db.execute(
            "INSERT INTO api_keys VALUES (?,?,?,?,NULL)",
            (
                key_id,
                name.strip(),
                hashlib.sha256(secret.encode()).digest(),
                created,
            ),
        )
    return {
        "id": key_id,
        "name": name.strip(),
        "created": created,
        "key": secret,
    }


def catalog(store):
    """List names and last use without disclosing secrets or their digests."""
    with store.connection() as db:
        rows = db.execute(
            "SELECT id,name,created,last_used FROM api_keys ORDER BY created DESC,id"
        ).fetchall()
    return [
        dict(zip(("id", "name", "created", "last_used"), row, strict=True))
        for row in rows
    ]


def revoke(store, key_id):
    """Remove an issued key immediately, preserving all unrelated keys."""
    if not ID.fullmatch(key_id):
        raise ValueError("Invalid application key ID")
    with store.connection() as db:
        matched = db.execute(
            "DELETE FROM api_keys WHERE id=?", (key_id,)
        ).rowcount
    if not matched:
        raise KeyError(key_id)


def identify(store, header):
    """Allow inference for a live application key and rate-limit usage writes."""
    if not isinstance(header, str) or not header.startswith("Bearer "):
        return False
    token = header[7:]
    if not FORMAT.fullmatch(token):
        return False
    digest = hashlib.sha256(token.encode()).digest()
    with store.connection() as db:
        row = db.execute(
            "SELECT id,last_used FROM api_keys WHERE digest=?", (digest,)
        ).fetchone()
        if row is None:
            return False
        stamp = now_ms()
        if row[1] is None or stamp - row[1] >= 60000:
            db.execute(
                "UPDATE api_keys SET last_used=? WHERE id=? AND (last_used IS NULL OR last_used<?)",
                (stamp, row[0], stamp - 59999),
            )
    return row[0]
