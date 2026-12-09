"""Regression tests for exact checkpoint layouts, captures and parity reports."""

import hashlib
import json
import os
import struct
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).resolve().parents[1] / "scripts")
    )
    import compile_qwen4_m2max

    return compile_qwen4_m2max


def write_draft(path, *, dtype="BF16", overlap=False, truncate=False):
    header = {}
    data = bytearray()
    for i in range(10):
        bank = ("attention_conv", "mlp_conv")[i % 2]
        start = len(data) - (8 if overlap and i == 1 else 0)
        header[f"layers.{i // 2}.{bank}.base_kernel"] = {
            "shape": [2, 2, 2048],
            "dtype": dtype,
            "data_offsets": [start, start + 16384],
        }
        data.extend(struct.pack("<4H", i, 0x8000, 0x3F80, 0xBF80) * 2048)
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    path.write_bytes(
        struct.pack("<Q", len(encoded))
        + encoded
        + data[: len(data) - int(truncate)]
    )
    return 8 + len(encoded)


def test_compiler_keeps_bf16_words_and_physical_offsets(scripts, tmp_path):
    path = tmp_path / "draft"
    first = write_draft(path)
    tables = scripts.coefficients(path)
    assert [offset for _, offset, _ in tables] == [
        first + i * 16384 for i in range(10)
    ]
    source = scripts.shader_tables(tables)
    assert source.count("constant ushort4 ") == 10
    assert f"case {first}ul:" in source
    assert "ushort4(0x0009,0x8000,0x3f80,0xbf80)" in source
    assert "default: return mk_fast_load4" in source


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"dtype": "F16"}, "layout"),
        ({"overlap": True}, "Overlapping"),
        ({"truncate": True}, "Incomplete"),
    ],
)
def test_compiler_rejects_incompatible_draft(
    scripts, tmp_path, change, message
):
    path = tmp_path / "draft"
    write_draft(path, **change)
    with pytest.raises(ValueError, match=message):
        scripts.coefficients(path)


def test_target_layout_pins_all_buffer_metadata(scripts, tmp_path):
    reference = hashlib.sha256()
    for i in range(1, 8):
        path = tmp_path / f"model-{i:05d}-of-00007.safetensors"
        header = f"header for shard {i}".encode()
        content = struct.pack("<Q", len(header)) + header + bytes([i])
        path.write_bytes(content)
        reference.update(struct.pack("<Q", len(content)) + content[:-1])
    assert scripts.target_layout(tmp_path) == reference.hexdigest()
    path.write_bytes(content[:-1] + b"z")
    assert scripts.target_layout(tmp_path) == reference.hexdigest()
    path.write_bytes(content + b"z")
    assert scripts.target_layout(tmp_path) != reference.hexdigest()
    path.write_bytes(b"\xff" * 8)
    with pytest.raises(ValueError, match="metadata"):
        scripts.target_layout(tmp_path)


def test_capture_requires_both_phases_and_valid_function_names(
    scripts, tmp_path
):
    path = tmp_path / "names"
    path.write_text("df_conv\nmk_prefill\ndf_conv\n")
    assert scripts.pipeline_names(path) == ["df_conv", "mk_prefill"]
    for invalid in ("df_conv\n", "df_conv\nmk_prefill()\n", ""):
        path.write_text(invalid)
        with pytest.raises(ValueError):
            scripts.pipeline_names(path)


def test_wrong_hardware_fails_before_accessing_models(
    scripts, monkeypatch, tmp_path
):
    monkeypatch.setattr(
        scripts,
        "identity",
        lambda: dict(chip="Apple M2 Max", ram_bytes=96 << 30, gpu_cores=30),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compile",
            "--capture",
            str(tmp_path / "input"),
            "--output",
            str(tmp_path / "profile"),
        ],
    )
    with pytest.raises(SystemExit) as error:
        scripts.main()
    assert error.value.code == 2
    assert not (tmp_path / "profile").exists()


def test_builtin_profile_covers_short_math_and_partial_captures(
    scripts, tmp_path
):
    names = scripts.pipeline_names(
        scripts.ROOT / "scripts/fixtures/qwen4-m2max-kernels.txt"
    )
    assert {
        "mk_mlx2_qmm_bf16_g64",
        "mk_mlx2_multi_bf16_g64",
        "mk_mlx2_glu_bf16_g64",
    } <= set(names)
    extra = tmp_path / "new-kernel"
    extra.write_text("mk_mlx2_qmm_bf16_g64\n")
    assert scripts.pipeline_names(extra, require_phases=False) == [
        "mk_mlx2_qmm_bf16_g64"
    ]


def test_logit_check_preserves_signed_zero_and_generated_ids(scripts, tmp_path):
    from check_qwen4_m2max import compare

    left, right = tmp_path / "left", tmp_path / "right"
    for folder, value, tokens in ((left, 0.0, [7]), (right, -0.0, [8])):
        folder.mkdir()
        (folder / "samples.json").write_text(
            json.dumps([dict(input_tokens=1, generated=tokens)])
        )
        (folder / "0-prefill_logits.f32").write_bytes(struct.pack("<f", value))
        (folder / "0-final_logits.f32").write_bytes(struct.pack("<f", 42))
    (result,) = compare(left, right)
    assert not result["same_tokens"]
    assert result["prefill_logits"] == dict(
        values=1, changed_words=1, max_abs=0.0
    )
    assert result["final_logits"]["changed_words"] == 0


def test_serve_passes_resolved_bundle_to_the_native_owner(
    monkeypatch, tmp_path
):
    from evoninfer import cli, config, instance, preferences
    from evoninfer.engine import load

    monkeypatch.setattr(cli, "Store", object)
    monkeypatch.setattr(instance, "model_lease", lambda target: nullcontext())
    monkeypatch.setattr(config, "model_path", lambda role: tmp_path)
    monkeypatch.setattr(
        preferences,
        "launch",
        lambda store, args: {
            "context": 4096,
            "max_tokens": 64,
            "effort": "off",
            "slots": 1,
        },
    )
    monkeypatch.setenv("EVONINFER_QWEN4_M2MAX_BUNDLE", "previous-profile")
    monkeypatch.setenv("EVONINFER_ENGINE_OWNER_PID", "0")
    monkeypatch.chdir(tmp_path)
    bundle = tmp_path / "profile"
    bundle.mkdir()
    (bundle / "manifest.json").write_text("{}")

    def start(*args):
        assert os.environ["EVONINFER_QWEN4_M2MAX_BUNDLE"] == str(
            bundle.resolve()
        )
        raise InterruptedError("Resolved the test profile")

    monkeypatch.setattr(load, "create", start)
    assert cli.main(["serve", "--qwen4-m2max-bundle", "missing"]) == 2
    assert os.environ["EVONINFER_QWEN4_M2MAX_BUNDLE"] == "previous-profile"
    assert cli.main(["serve", "--qwen4-m2max-bundle", "profile"]) == 2
    assert os.environ["EVONINFER_QWEN4_M2MAX_BUNDLE"] == str(bundle.resolve())


def test_delivery_retry_uses_current_pipeline_counts():
    from evoninfer.engine.backend import LocalBackend

    def attempt(hits, misses):
        return dict(
            usage=dict(completion_tokens=5, prompt_tokens=10),
            nanoattention=dict(
                cache_after=15,
                kv_valid_bytes=64,
                qwen4_m2max_embedded=1,
                qwen4_m2max_archive_hits=hits,
                qwen4_m2max_archive_misses=misses,
            ),
        )

    result = LocalBackend._merge_attempts(
        attempt(73, 0), attempt(104, 1), True, "tool_repair"
    )
    assert result["nanoattention"]["qwen4_m2max_archive_hits"] == 104
    assert result["nanoattention"]["qwen4_m2max_archive_misses"] == 1


def test_serve_help_describes_local_bundle_and_memory(capsys):
    from evoninfer import cli

    with pytest.raises(SystemExit) as shown:
        cli.main(["serve", "--help"])
    assert shown.value.code == 0
    text = capsys.readouterr().out
    assert "--qwen4-m2max-bundle" in text
    assert "75% of RAM" in text
