"""Execute reproducible evaluations with per-case progress and cancellation."""

import decimal
import fcntl
import re
import secrets
import threading
import time
import uuid

from evoninfer import code_eval, datasets, inventory
from evoninfer.client import Client, calls, tool_result, tools_for
from evoninfer.config import state_dir
from evoninfer.store import now_ms


def grade_case(client, case):
    """Score one bundled or custom case through the selected client."""
    kind = case["kind"]
    if kind == "inventory":
        result = inventory.inventory_case(client, case["seed"])
        return dict(
            passed=result["valid"],
            detail=f"{result['correct_turns']}/10 states · audit {result['final_audit']}",
            turns=[
                dict(turn=r["turn"], correct=r["correct"])
                for r in result["turns"]
            ],
        )
    if kind == "code":
        return code_eval.exercise(client, case["id"])
    if kind == "receipt":
        import json

        ticket = case["ticket"]
        receipt = secrets.token_hex(5)
        fn = {
            "name": "read_ci_run",
            "description": "Get CI state and receipt for the exact run ID.",
            "parameters": {
                "type": "object",
                "properties": {"ticket": {"type": "string"}},
                "required": ["ticket"],
            },
        }
        tools = tools_for([fn])
        msgs = [
            dict(
                role="user",
                content=case["prompt"]
                + ' Use read_ci_run. After the tool returns, reply only with JSON containing "status" and "receipt".',
            )
        ]
        msg = client.turn(msgs, tools)
        batch = calls(msg)
        if len(batch) != 1 or batch[0][1:] != (
            "read_ci_run",
            {"ticket": ticket},
        ):
            return dict(passed=False, detail="Incorrect tool or ticket")
        expected = {"status": case["status"], "receipt": receipt}
        msgs.extend(
            [msg, tool_result(batch[0][0], batch[0][1], json.dumps(expected))]
        )
        answer = client.turn(msgs, tools)
        try:
            actual = json.loads((answer.get("content") or "").strip())
        except ValueError:
            actual = None
        passed = not answer.get("tool_calls") and actual == expected
        return dict(
            passed=passed,
            detail="Verified tool, status and receipt"
            if passed
            else "Final JSON did not match the tool result",
        )
    prompt = case["prompt"]
    if kind == "number":
        prompt += "\nEnd with #### followed by only the final number."
    reply = client.turn([dict(role="user", content=prompt)], cap=1536)
    answer = (reply.get("content") or "").strip()
    if kind == "number":
        found = re.search(r"(?:####\s*|^)(-?[\d,]+(?:\.\d+)?)\s*\Z", answer)
        try:
            passed = bool(
                found
                and decimal.Decimal(found[1].replace(",", ""))
                == decimal.Decimal(case["expected"])
            )
        except decimal.InvalidOperation:
            passed = False
    elif kind == "exact":
        passed = answer == case["expected"]
    else:
        raise ValueError("Unsupported grading method")
    return dict(
        passed=passed,
        detail="Answer matched" if passed else "Answer did not match",
        answer=answer[-200:],
    )


class Runs:
    """Work on one evaluation at a time across CLI and console processes."""

    def __init__(self, store, url, key, allow_code=False):
        self.store, self.url, self.key, self.allow_code = (
            store,
            url,
            key,
            allow_code,
        )
        self.thread = None
        self.lock_path = state_dir() / "evaluation.lock"
        # Only the lock owner may recover a run abandoned by a previous process.
        with self.lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            for old in store.rows("runs"):
                if old["status"] in ("running", "cancelling"):
                    old.update(status="interrupted", finished=now_ms())
                    store.record("runs", old)

    def start(
        self, key, limit=None, effort="off", connection=None, allow_code=False
    ):
        data = datasets.get(self.store, key)
        if type(allow_code) is not bool:
            raise ValueError("allow_code must be a boolean")
        if any(c["kind"] == "code" for c in data["cases"]):
            if not (self.allow_code or allow_code):
                raise PermissionError(
                    "Enable code grading for this run or use --allow-code-tests"
                )
            if not code_eval.runtime():
                raise ValueError(
                    "Code grading requires macOS and a local Python interpreter"
                )
        if limit is not None and (
            type(limit) is not int or not 1 <= limit <= len(data["cases"])
        ):
            raise ValueError("Case limit is outside the dataset")
        if effort not in ("off", "low", "high", "xhigh"):
            raise ValueError("Unsupported reasoning effort")
        lock = self.lock_path.open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            raise BlockingIOError("An evaluation is already running") from None
        cases = data["cases"][:limit]
        run = dict(
            id=uuid.uuid4().hex[:16],
            dataset=key,
            name=data["name"],
            digest=datasets.checksum(data),
            effort=effort,
            status="running",
            started=now_ms(),
            finished=None,
            total=len(cases),
            passed=0,
            cases=[],
        )
        try:
            self.store.record("runs", run)
            self.thread = threading.Thread(
                target=self._execute,
                args=(lock, run, cases, connection or (self.url, self.key)),
                daemon=True,
            )
            self.thread.start()
        except BaseException:
            lock.close()
            raise
        return run["id"]

    def cancel(self, run_id):
        with self.store.connection() as db:
            import json

            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT body FROM runs WHERE id=?", (run_id,)
            ).fetchone()
            if not row:
                raise KeyError(run_id)
            run = json.loads(row[0])
            if run["status"] == "running":
                db.execute(
                    "INSERT OR REPLACE INTO settings VALUES (?,?)",
                    ("cancel-" + run_id, "true"),
                )

    def _execute(self, lock, run, cases, connection):
        cancel_key = "cancel-" + run["id"]

        def cancelled():
            return self.store.setting(cancel_key)

        from evoninfer import adaptive

        try:
            before = adaptive.observe(self.store, connection, run)
            for case in cases:
                if cancelled():
                    break
                client = Client(
                    *connection,
                    run["id"] + "-" + case["id"],
                    run["effort"],
                    cancelled,
                )
                start = time.monotonic()
                try:
                    score = grade_case(client, case)
                except InterruptedError:
                    break
                except Exception as error:
                    score = dict(passed=False, detail=str(error)[:300])
                score.update(
                    id=case["id"],
                    elapsed_ms=round((time.monotonic() - start) * 1000, 2),
                    requests=client.requests,
                )
                run["passed"] += int(score["passed"])
                run["cases"].append(score)
                self.store.record("runs", run)
            run["status"] = "cancelled" if cancelled() else "complete"
            if (
                before
                and run["status"] == "complete"
                and before == adaptive.observe(self.store, connection, run)
            ):
                run["tuning"] = before
        except Exception:
            run["status"] = "interrupted"
        finally:
            run["finished"] = now_ms()
            try:
                self.store.record("runs", run)
                with self.store.connection() as db:
                    db.execute(
                        "DELETE FROM settings WHERE key=?", (cancel_key,)
                    )
            finally:
                lock.close()
