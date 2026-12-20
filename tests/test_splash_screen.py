"""Cross-engine measurements must preserve exact tool arguments and context."""

from pathlib import Path

import httpx
import pytest


@pytest.fixture
def screen(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import screen_splash

    return screen_splash


def test_fragmented_arguments_preserve_indentation(screen):
    parts = [
        dict(id="a", type="function", function=dict(name="edit", arguments="")),
        dict(function=dict(arguments='{"new":"  ')),
        dict(function=dict(arguments='  return x"}')),
    ]
    result = screen.merge_calls(parts)
    assert result[0]["function"]["arguments"] == '{"new":"    return x"}'
    assert parts[0]["function"]["arguments"] == ""
    with pytest.raises(ValueError):
        screen.merge_calls(parts[1:])
    assert len(screen.merge_calls([parts[0], parts[0]])) == 2


@pytest.mark.parametrize(
    "invalid",
    [
        dict(root="alias"),
        dict(max_model_len=16384),
        dict(owned_by="other"),
        dict(id="other"),
    ],
)
def test_refuse_mismatched_peer(screen, invalid):
    item = dict(owned_by="splash", id="model", max_model_len=32768)

    def respond(request):
        return httpx.Response(200, json=dict(data=[item]))

    with httpx.Client(
        transport=httpx.MockTransport(respond), base_url="http://127.0.0.1"
    ) as client:
        screen.identify(client, "model")
        item.update(invalid)
        with pytest.raises(ValueError):
            screen.identify(client, "model")
