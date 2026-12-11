"""Bound every model-verified alternative to one observation and its token cap."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from experiments.anchor_formats import alternatives  # noqa: E402


def encode(text, *, add_special_tokens):
    assert not add_special_tokens
    return [ord(char) for char in text]


def test_alternatives_keep_distinct_start_tokens_and_current_values():
    primary = encode('{"x":2}', add_special_tokens=False)
    choices = alternatives('{"x":2}', primary, encode, 64)
    assert [chr(row[0]) for row in choices] == ["`", "\n"]
    assert all('"x":2' in "".join(map(chr, row)) for row in choices)
    assert not alternatives('{"x":2}', primary, encode, len(primary))


def test_invalid_ineligible_values_have_no_alternatives():
    for value in ("17", "{", '{"x":NaN}', '{"x":"<|im_end|>"}', None):
        assert not alternatives(value, [1, 2, 3], encode, 64)
