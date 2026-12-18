"""Keep automatic routes and startup bound to the same reviewed reader."""

import dataclasses
from types import SimpleNamespace

import pytest

from evoninfer import config, hardware, mac_profiles, paged_model
from evoninfer.engine import providers

GIB = 1 << 30


def host(size):
    return dict(
        chip="Apple M4",
        os="macOS 26.6",
        arch="arm64",
        ram_bytes=size * GIB,
        gpu_cores=10,
    )


def recommend(size):
    return mac_profiles.recommend(
        host(size), size * GIB * 3 // 4, native=True, paged=True, sparse=True
    )


@pytest.mark.parametrize(
    ("size", "name"),
    [
        (16, "llama-cpp"),
        (32, "llama-cpp"),
        (48, "nanoattention-metal"),
        (64, "nanoattention-metal"),
        (96, "nanoattention-metal"),
    ],
)
def test_default_provider(size, name):
    assert recommend(size)["engine_provider"] == name


def test_specialist_can_own_only_one_device_and_budget(monkeypatch):
    seen = []

    def build(args, profile, machine, total):
        seen.append((machine, total))
        return SimpleNamespace(profile={})

    custom = dataclasses.replace(
        providers.PAGED,
        name="fixture-reader",
        probe=lambda device, variant: (
            device.host == host(16) and device.budget == 12 * GIB
        ),
        build=build,
        describe=lambda device, profile: "Fixture",
    )
    monkeypatch.setitem(providers.REGISTRY, custom.name, custom)
    monkeypatch.setitem(
        providers.ROUTES, "iq1", (custom.name, providers.PAGED.name)
    )
    plan = recommend(16)
    assert plan["engine_provider"] == custom.name
    assert plan["engine"] == "Fixture"
    assert recommend(24)["engine_provider"] == providers.PAGED.name
    assert recommend(32)["engine_provider"] == providers.PAGED.name
    monkeypatch.setattr(hardware, "identity", lambda: host(16))
    args = SimpleNamespace(
        gguf="test", gguf_variant=plan["variant"], engine_provider=custom.name
    )
    profile = dict(total_mib=12288, metal_limit_mib=0)
    assert (
        providers.build(args, profile).profile["engine_provider"] == custom.name
    )
    # Never silently swap to a different backend when capabilities change.
    monkeypatch.setattr(hardware, "identity", lambda: host(24))
    with pytest.raises(ValueError, match="no longer available"):
        providers.build(args, profile)
    assert seen == [(host(16), 12 * GIB)]


@pytest.mark.parametrize("name", ["unknown", "nanoattention-metal"])
def test_reject_unknown_provider_or_wrong_weight_format(name):
    args = SimpleNamespace(
        gguf="test", gguf_variant=paged_model.VARIANT, engine_provider=name
    )
    with pytest.raises(ValueError, match="selected weights"):
        providers.build(args, dict(total_mib=12288, metal_limit_mib=0))


def test_vanished_reader_blocks_startup(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "build_dir", lambda: tmp_path)
    args = SimpleNamespace(
        gguf="test",
        gguf_variant=paged_model.BALANCED,
        engine_provider="llama-cpp",
    )
    with pytest.raises(ValueError, match="no longer available"):
        providers.build(args, dict(total_mib=24576, metal_limit_mib=0))
