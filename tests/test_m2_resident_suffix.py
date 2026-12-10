"""Formatting predictions never keep or substitute observations between requests."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from experiments.resident_suffix import compose, identify  # noqa: E402

from evoninfer.vendor.qwen4_tool_protocol import IM_END  # noqa: E402


@pytest.mark.parametrize(
    "old,new,expected",
    [
        ('{"x":1}', '{"y": 8}', '{"y":8}'),
        ('{"x": 1}', '["y",8]', '["y", 8]'),
        ('{\n  "x": 1\n}', '{"z":false}', '{\n  "z": false\n}'),
        ('```json\n{"x":1}\n```', '{"fresh": 2}', '```json\n{"fresh":2}\n```'),
    ],
)
def test_styles_render_only_new_values(old, new, expected):
    style = identify(old)
    assert style is not None
    assert compose(new, style) == expected + IM_END


def test_raw_observation_and_unsupported_inputs():
    assert compose("[ 1, 2 ]", None) == "[ 1, 2 ]" + IM_END
    for text in (None, "broken", '"a"', json.dumps({"x": IM_END}), "x" * 4097):
        assert compose(text, None) is None
    assert identify("free text") is None
