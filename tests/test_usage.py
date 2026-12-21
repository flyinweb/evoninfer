"""Exercise owner-only family usage over both public model APIs and live sockets."""

import concurrent.futures
import json
import socket
import threading

import httpx
from conftest import wait_for_usage

from evoninfer import keys, usage
from evoninfer.config import MODEL


def auth(secret):
    return {"Authorization": "Bearer " + secret}


def test_family_usage_without_request_tracing(system):
    url = system.url[:-3] + "/nano/usage/7"
    family = keys.issue(system.store, "Family laptop")
    guest = keys.issue(system.store, "Guest")
    owner = auth(system.key)
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "private sample"}],
    }
    with httpx.Client(timeout=5, trust_env=False) as client:

        def read():
            return client.get(url, headers=owner).json()

        assert client.get(url, headers=auth(guest["key"])).status_code == 403
        assert (
            client.post(
                system.url + "/chat/completions",
                json=body,
                headers=auth(family["key"]),
            ).status_code
            == 200
        )
        assert (
            client.post(
                system.url + "/responses",
                json={"model": MODEL, "input": "sample", "stream": True},
                headers=auth(guest["key"]),
            ).status_code
            == 200
        )
        assert (
            client.post(
                system.url + "/chat/completions",
                json={"messages": []},
                headers=auth(guest["key"]),
            ).status_code
            == 400
        )
        assert client.get(system.url + "/models").status_code == 401
        assert (
            client.get(system.url + "/models", headers=owner).status_code == 200
        )
        snapshot = wait_for_usage(
            read,
            lambda v: (
                v["totals"]["requests"] == 4 and v["denied_requests"] == 1
            ),
        )
        rows = {r["id"]: r for r in snapshot["keys"]}
        assert (
            rows[family["id"]]["requests"],
            rows[guest["id"]]["requests"],
            rows["owner"]["requests"],
        ) == (1, 2, 1)
        assert rows[guest["id"]]["errors"] == 1
        assert rows[family["id"]]["last_used"] > 0
        assert snapshot["totals"] == dict(
            requests=4, errors=1, input_tokens=24, output_tokens=4
        )
        assert system.store.rows("traces") == []
        keys.revoke(system.store, family["id"])
        row = next(r for r in read()["keys"] if r["id"] == family["id"])
        assert row["revoked"] and row["name"] == "Family laptop"
        for text in (system.key, guest["key"], family["key"], "private sample"):
            assert text not in json.dumps(snapshot)
        assert (
            client.get(url.removesuffix("7") + "31", headers=owner).status_code
            == 400
        )
        assert read()["totals"] == snapshot["totals"]


def test_live_connections_queue_and_generation(system):
    key = keys.issue(system.store, "Shared Mac")
    system.backend.resume.clear()
    permit = threading.BoundedSemaphore(1)

    class Gate:
        def acquire_for(self, payload):
            return permit.acquire(timeout=5)

        def release(self):
            permit.release()

    system.backend.gate = Gate()

    def call():
        return httpx.post(
            system.url + "/chat/completions",
            headers=auth(key["key"]),
            json={
                "model": MODEL,
                "messages": [{"role": "user", "content": "number"}],
            },
            timeout=5,
        )

    def read():
        return httpx.get(
            system.url[:-3] + "/nano/usage", headers=auth(system.key)
        ).json()

    with socket.create_connection(
        ("127.0.0.1", system.api.server_port)
    ) as idle:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(call)
            try:
                assert system.backend.entered.wait(3)
                second = pool.submit(call)
                live = wait_for_usage(
                    read, lambda v: v["queued"] == 1 and v["generating"] == 1
                )
                assert live["open_connections"] == 3
                row = next(r for r in live["keys"] if r["id"] == key["id"])
                assert (
                    row["open_connections"],
                    row["generating"],
                    row["queued"],
                ) == (2, 1, 1)
            finally:
                system.backend.resume.set()
            assert first.result().is_success and second.result().is_success
        idle.close()
    done = wait_for_usage(
        read,
        lambda v: not v["open_connections"] and v["totals"]["requests"] == 2,
    )
    assert done["queued"] == done["generating"] == 0


def test_utc_windows_and_persistence(system, monkeypatch):
    clock = [50 * usage.DAY_MS - 1]
    monkeypatch.setattr(usage, "now_ms", lambda: clock[0])
    counter = usage.Usage(system.store)
    for age in (0, 1, 8, 31):
        clock[0] = (50 + age) * usage.DAY_MS - 1
        counter.record("owner", 200, {"input_tokens": 2})
        restored = usage.Usage(system.store)
        assert restored.snapshot(1)["totals"]["requests"] == 1
        if age == 1:
            assert restored.snapshot(7)["totals"]["requests"] == 2
    assert restored.snapshot(30)["totals"]["requests"] == 2


def test_daily_key_errors_and_denials_stay_separate(system, monkeypatch):
    start = 50 * usage.DAY_MS
    clock = [start - 1]
    monkeypatch.setattr(usage, "now_ms", lambda: clock[0])
    counter = usage.Usage(system.store)
    key = keys.issue(system.store, "Laptop")
    counter.record(key["id"], 200, {"input_tokens": 10, "output_tokens": 2})
    counter.record("denied", 401, {})
    clock[0] = start
    counter.record(key["id"], 400, {})
    counter.record("owner", 200, {"input_tokens": 4})
    data = counter.snapshot(7)
    assert len(data["daily"]) == 7
    assert all(not d["keys"] for d in data["daily"][:-2])
    before, after = data["daily"][-2:]
    assert before["denied_requests"] == 1 and after["denied_requests"] == 0
    assert before["keys"] == [
        dict(
            id=key["id"],
            requests=1,
            errors=0,
            input_tokens=10,
            output_tokens=2,
            last_used=start - 1,
        )
    ]
    assert {k["id"]: k["errors"] for k in after["keys"]} == {
        "owner": 0,
        key["id"]: 1,
    }
    assert key["key"] not in json.dumps(data)
    assert not counter.snapshot(1)["daily"]
    for field in usage.COUNTS:
        assert (
            sum(k[field] for d in data["daily"] for k in d["keys"])
            == data["totals"][field]
        )
