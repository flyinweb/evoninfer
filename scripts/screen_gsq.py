"""Screen GSQ-RCO using the upstream BF16 n-gram shard and the local PLE worker."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import screen_quantized_peers as peers
from check_agent_32k import require
from perf_journal import ROOT, sha

from evoninfer.engine.gguf import worker_command

FOLDER = ROOT / ".build/gsq"
WEIGHTS = {
    "IQ2_S": "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11",
    "IQ3_XXS": "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
}
NGRAM = "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"


def launch(name, port):
    """Reject a substituted n-gram table even if it has the right filename."""
    require(name in WEIGHTS, "Unsupported GSQ build")
    first, second = [
        FOLDER / f"Qwen4-35B-A3B-GSQ-RCO-{name}-0000{i}-of-00002.gguf"
        for i in (1, 2)
    ]
    require(
        sha(first) == WEIGHTS[name] and sha(second) == NGRAM,
        "GSQ source digest mismatch",
    )
    cmd = worker_command(
        ROOT / ".build/reader/libexec/llama/llama-server",
        first,
        "127.0.0.1",
        32768,
    )
    for key, value in [
        ("--device", "MTL0"),
        ("--n-gpu-layers", "999"),
        ("--batch-size", "512"),
        ("--ubatch-size", "256"),
    ]:
        cmd[cmd.index(key) + 1] = value
    cmd.remove("--cpu-moe")
    cmd.remove("--log-disable")
    cmd.extend(
        [
            "--port",
            str(port),
            "--flash-attn",
            "on",
            "--reasoning",
            "off",
            "--override-tensor",
            r"^token_embd\.weight$=CPU",
        ]
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("EVON", "LLAMA_ARG_", "GGML_"))
    }
    env["EVONINFER_PLE_MIB"] = "64"
    return cmd, env, {}


if __name__ == "__main__":
    with patch.object(peers, "launch", launch):
        peers.main(sys.argv[1], Path(sys.argv[2]))
