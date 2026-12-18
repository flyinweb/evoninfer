"""Check the mapped expert policy independently of model availability."""

import hashlib
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from evoninfer import paged_model
from evoninfer.engine import gguf

ROOT = Path(__file__).resolve().parents[1]


def test_profiles_use_caller_workspace_language_and_workload():
    base = dict(
        prompt_cache_key="work",
        user="u",
        messages=[dict(role="user", content="Edit parser.py")],
    )
    key = gguf.expert_scope(base, "a")
    assert len(bytes.fromhex(key)) == hashlib.sha256().digest_size
    assert key == gguf.expert_scope(
        base | dict(messages=[dict(role="user", content="Fix parser.py")]), "a"
    )
    assert key != gguf.expert_scope(base, "b")
    assert gguf.expert_scope({"messages": []}, "a") is None
    for change in (
        dict(user="other"),
        dict(prompt_cache_key="elsewhere"),
        dict(tools=[{}]),
        dict(metadata={"language": "go"}),
        dict(metadata={"repository": "second"}),
        dict(metadata={"task": "review"}),
    ):
        assert key != gguf.expert_scope(base | change, "a")
    # The optional domain is never a substitute for exact prompt isolation.
    other = base | dict(
        messages=[dict(role="system", content="different"), *base["messages"]]
    )
    assert gguf.prefix_scope(base, "a") != gguf.prefix_scope(other, "a")


def test_expert_hints_require_local_opt_in_and_reader(monkeypatch, tmp_path):
    binary = tmp_path / "llama-server"
    reader = paged_model.Reader(paged_model.VARIANT, True, 64, 512)
    monkeypatch.delenv("EVONINFER_GGUF_EXPERT_MIB", raising=False)
    assert gguf.expert_budget(binary, reader) == 0
    monkeypatch.setenv("EVONINFER_GGUF_EXPERT_MIB", "512")
    with pytest.raises(ValueError):
        gguf.expert_budget(binary, reader)
    (tmp_path / "evon-experts-v1").touch()
    assert gguf.expert_budget(binary, reader) == 512
    for invalid in (
        None,
        paged_model.Reader(paged_model.VARIANT, False, 0, 64),
        paged_model.Reader(paged_model.BALANCED, True, 64, 256, Path("draft")),
    ):
        with pytest.raises(ValueError):
            gguf.expert_budget(binary, invalid)
    for value in ("-1", "1048576", "true", "512.0"):
        monkeypatch.setenv("EVONINFER_GGUF_EXPERT_MIB", value)
        with pytest.raises(ValueError):
            gguf.expert_budget(binary, reader)


def test_worker_rejects_inherited_native_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("EVON_EXPERT_AUTO", "1")
    monkeypatch.setenv("EVON_EXPERT_ROUTES", "1")
    monkeypatch.setenv("EVON_EXPERT_MIB", "999999")
    monkeypatch.setenv("EVON_EXPERT_LIMIT_MIB", "999999")
    spawn = MagicMock()
    monkeypatch.setattr(gguf.subprocess, "Popen", spawn)
    worker = gguf.Worker(tmp_path / "reader", tmp_path / "model", 16384)
    try:
        env = spawn.call_args_list[0].kwargs["env"]
        assert (
            "EVON_EXPERT_AUTO" not in env
            and "EVON_EXPERT_ROUTES" not in env
            and "EVON_EXPERT_MIB" not in env
            and "EVON_EXPERT_LIMIT_MIB" not in env
        )
    finally:
        worker.close()


def test_native_admission_decay_and_page_bounds(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler not available")
    exe = tmp_path / "policy"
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
            str(exe),
        ],
        text=True,
        check=True,
        input=r"""
#include "expert_policy.h"
#include <cassert>
int main() {
  using namespace evon;
  assert(ProbeDue(1, 63, false));
  assert(!ProbeDue(1, 64, false));
  assert(ProbeDue(7, 64, false));
  assert(ProbeDue(1, 64, true));
  Heat heat(4);
  heat.Observe(1); heat.Observe(1); heat.Observe(0); heat.Observe(0);
  heat.Observe(3); heat.Observe(4);
  heat.Rank(1, false);
  assert(heat.hot.size() == 1 && heat.tags[0] == 1 && heat.tags[1] == -2);
  heat.Observe(1);
  heat.Rank(1, false);
  assert(heat.hot[0] == 1 && heat.tags[1] == 2);
  heat.Rank(0, false);
  assert(heat.hot.empty() && heat.tags[1] == -2);
  heat.Rank(4, true); heat.Rank(4, true);
  assert(heat.hot.empty());
  constexpr size_t mib = 1 << 20;
  for (int level : {0,2,4}) assert(ExpertBudget(512*mib,level,2000*mib,0,0)==0);
  assert(ExpertBudget(512*mib,1,512*mib,0,0)==0);
  assert(ExpertBudget(512*mib,1,768*mib,0,0)==256*mib);
  assert(ExpertBudget(512*mib,1,2000*mib,90,100)==448*mib);
  assert(ExpertBudget(512*mib,1,2000*mib,12,100)==512*mib);
  const auto span=PageSpan(4096,8192,8190,10,4096);
  assert(span.first==4096 && span.size==8192);
  assert(!PageSpan(4096,8192,4095,1,4096).size);
  assert(!PageSpan(4096,8192,12287,2,4096).size);
  assert(!PageSpan(4096,8192,4096,0,4096).size);
  assert(!PageSpan(UINTPTR_MAX-8,16,UINTPTR_MAX-8,4,4).size);
}
""",
    )
    subprocess.run([exe], check=True)


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin mincore semantics")
def test_advisor_on_disposable_cold_and_warm_file(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler not available")
    exe = tmp_path / "pages"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-I",
            str(ROOT / "native/evon-ple"),
            str(ROOT / "tests/expert_pages_probe.cpp"),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([exe], check=True)
