"""Exercise the Qwen recurrence control, numerical and study boundaries."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from evoninfer import paged_model
from evoninfer.engine import gguf

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import measure_paged_agent

    return measure_paged_agent


def test_math_matches_destination_norm_without_replacing_it(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("No C++ compiler")
    probe = tmp_path / "norm"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I",
            str(ROOT / "native/evon-ple"),
            "-x",
            "c++",
            "-",
            "-o",
            str(probe),
        ],
        input=r"""
#include "feedback_math.h"
#include <cassert>
int main() {
  std::vector<float> s{0, 2};
  const std::vector<float> d{3, 4};
  assert(EvonMatchNorm(d, s, 0.07));
  assert(s[0] == 0 && std::abs(s[1] - 0.35) < 1e-6);
  assert(d[0] == 3 && d[1] == 4);
  assert(!EvonMatchNorm({}, s, 0.07));
  assert(!EvonMatchNorm({1}, s, 0.07));
  assert(!EvonMatchNorm({NAN, 1}, s, 0.07));
  assert(!EvonMatchNorm(d, s, INFINITY));
  assert(EvonMatchNorm(d, s, 0.0));
  assert(s[0] == 0 && s[1] == 0);
  assert(!EvonMatchNorm(d, s, 0.07));
  s[0] = INFINITY;
  assert(!EvonMatchNorm(d, s, 0.07));
}
""",
        text=True,
        check=True,
    )
    subprocess.run([probe], check=True)


def test_normal_worker_discards_inherited_feedback(
    monkeypatch, tmp_path, study
):
    monkeypatch.setenv("EVON_QWEN_FEEDBACK", "serial")
    spawn = MagicMock()
    monkeypatch.setattr(gguf.subprocess, "Popen", spawn)
    binary = tmp_path / "llama-server"
    for cls, expected in [
        (paged_model.Reader, None),
        (study.ShamTrial, "sham"),
        (study.SerialTrial, "serial"),
    ]:
        reader = cls(paged_model.VARIANT, True, 64, 1)
        (tmp_path / "evon-feedback-v1").touch()
        worker = gguf.Worker(binary, tmp_path / "model", 16384, reader)
        try:
            args, kwargs = spawn.call_args_list[-2]
            assert kwargs["env"].get("EVON_QWEN_FEEDBACK") == expected
            if expected:
                flags = args[0]
                assert int(flags[flags.index("--batch-size") + 1]) >= 2
                assert flags[flags.index("--ubatch-size") + 1] == "1"
        finally:
            worker.close()


@pytest.mark.parametrize(
    "metal,draft,marker",
    [(True, None, False), (False, None, True), (True, Path("draft"), True)],
)
def test_feedback_requires_supported_worker(
    monkeypatch, tmp_path, study, metal, draft, marker
):
    spawn = MagicMock()
    monkeypatch.setattr(gguf.subprocess, "Popen", spawn)
    if marker:
        (tmp_path / "evon-feedback-v1").touch()
    reader = study.SerialTrial(paged_model.VARIANT, metal, 64, 1, draft)
    with pytest.raises(ValueError, match="Recirculation"):
        gguf.Worker(tmp_path / "reader", tmp_path / "model", 16384, reader)
    spawn.assert_not_called()


def test_feedback_counts_cached_tokens_and_rejects_silent_fallback(study):
    calls = [dict(input_tokens=11, cached=5, output_tokens=3)]
    row = dict(
        arm="serial",
        calls=calls,
        feedback=dict(positions=8, outputs=3, changed=3),
    )
    study.verify_feedback(row)
    for bad in [dict(positions=9), dict(changed=0), dict(changed=2)]:
        with pytest.raises(ValueError):
            study.verify_feedback(row | dict(feedback=row["feedback"] | bad))
    for arm in ("single", "sham"):
        with pytest.raises(ValueError):
            study.verify_feedback(row | dict(arm=arm))


def test_oracle_distinguishes_experts_across_layers_and_banks(study):
    groups = [SimpleNamespace(layers=[0, 1]), SimpleNamespace(layers=[2])]
    trace = (3, 1, groups, [(0, 1, [7, 7, 7]), (1, 1, [7, 7]), (2, 1, [3])])
    result = study.static_oracle(trace, lambda group, mib, zero, k: 1)
    assert result["unique_layer_experts"] == 3
    assert result["selections"] == 6
    assert result["capacity"]["512"] == dict(slots=2, covered=4)


def test_native_bank_counters_keep_only_bucket_totals(study):
    log = (
        b"unused worker detail\n"
        b"llama_moe_cache: ubatch <= 8: hits = 30, misses = 10 "
        b"(0 on the CPU), hit rate = 75.00%, uploaded = 7.21 MiB\n"
        b"llama_moe_cache: ubatch  > 8: hits = 2, misses = 8 "
        b"(1 on the CPU), hit rate = 20.00%, uploaded = 4.95 MiB\n"
    )
    assert study.bank_counters(log) == {
        "small": dict(hits=30, misses=10, cpu=0, uploaded_mib=7.21),
        "larger": dict(hits=2, misses=8, cpu=1, uploaded_mib=4.95),
    }
    assert study.bank_counters(b"no statistics") == {}
