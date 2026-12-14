"""Check retry isolation after an uncommitted native numerical failure."""

from unittest.mock import patch

import pytest

from evoninfer.engine.backend import LocalBackend, NonFiniteGeneration
from evoninfer.vendor.qwen4_adapter import Qwen4Backend


def test_one_retry_replays_exact_tokens_with_a_fresh_worker():
    backend = object.__new__(LocalBackend)
    backend.use_draft = True
    backend.closed = False
    backend.epoch = 3
    plan = dict(
        ids=[4, 9, 16],
        suffix=[16],
        reused=2,
        epoch=1,
        budget=17,
        tools=[],
        decode_options={"hint_width": 8},
    )
    with patch.object(
        Qwen4Backend,
        "execute",
        side_effect=[NonFiniteGeneration(), {"nanoattention": {}}],
    ) as run:
        result = backend.execute(plan)
    replay = run.call_args_list[1].args[0]
    assert replay["ids"] == replay["suffix"] == [4, 9, 16]
    assert replay["budget"] == 17 and replay["reset"] and replay["reused"] == 0
    assert replay["epoch"] == 3 and replay["decode_options"] == {
        "verify_cap": 1
    }
    assert result["nanoattention"]["numerical_retries"] == 1


@pytest.mark.parametrize("use_draft, attempts", [(True, 2), (False, 1)])
def test_numerical_failure_respects_the_worker_capabilities(
    use_draft, attempts
):
    backend = object.__new__(LocalBackend)
    backend.use_draft = use_draft
    backend.closed = False
    backend.epoch = 2
    with (
        patch.object(
            Qwen4Backend, "execute", side_effect=NonFiniteGeneration()
        ) as run,
        pytest.raises(NonFiniteGeneration),
    ):
        backend.execute(dict(ids=[1], epoch=1, tools=[], decode_options={}))
    assert run.call_count == attempts
