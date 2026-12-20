"""Bound detection of broken peers during otherwise silent model generation."""

import queue
import time

from evoninfer.peer import check_peer


def wait_for_frame(results, connection, *, timeout=2.0):
    """Return the next frame or raise Empty when the SSE heartbeat is due.

    Keep the wire cadence independent of the cancellation check. A valid
    half-closed connection must still receive its entire response.
    """
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise queue.Empty
        try:
            return results.get(timeout=min(0.1, remaining))
        except queue.Empty:
            check_peer(connection)
