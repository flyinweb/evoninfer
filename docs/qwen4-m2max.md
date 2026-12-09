# Qwen4 on the 38-core M2 Max

This experimental compiler builds a local Metal pipeline archive for the 96 GiB, 38-core Apple M2 Max, the pinned Qwen4-35B-A3B affine 4-bit checkpoint and its BF16 DFlash2 draft. A worker can use the archive through the ordinary evoninfer API. The installed service uses its standard profile by default. [Measurements](qualification.md#qwen4-on-the-38-core-m2-max)

## What the compiler fixes

| Operation | Values known at compile time |
| --- | --- |
| Target expert gate, up, SwiGLU and down projections | 2,048 hidden channels, 512 expert channels, eight selected routes. The covered kernels use Q4 groups of 64. The model selects the expert IDs for every token from its 256 experts. |
| Draft grouped convolution | Five draft layers, 2,048 hidden channels, 128 groups of 16 and two taps. The optional embedded variant compiles ten real BF16 tables, 81,920 coefficients in total. |
| Pipeline selection | The local worker records Metal functions it actually dispatches during prefill, target verification, draft generation and other steps of the chosen workload. The builder checks every selected pipeline against the serialized archive in a fresh process. |

The target's quantized projection weights stay packed in the mapped checkpoint. The compiler checks the target configuration, shard index, sizes and raw tensor headers of all seven shards. It hashes the entire draft because the embedded lookup uses physical byte offsets into that file. The GPU verification compares every embedded word with the original checkpoint and exercises the fallback for an unknown offset. Prompt length, KV positions, expert routing and accepted draft length remain input-dependent.

The runtime loads the archive's precompiled pipeline states and builds the Metal library from the matched shader source to resolve function names. A long prompt still executes multiple GPU dispatches. This implementation keeps the existing synchronization boundaries and numerical mode.

## Build and run

Start from the source checkout with the [native toolchain](development.md). The compiler includes the 142 functions exercised by the pinned agent, math, code, ledger and numerical probes on this Mac. It builds from that list without an initial capture. Run one server for the model. If a managed instance already owns the model, stop it before launching a source worker.

```sh
make setup native
uv run --locked evoninfer models fetch
run="$PWD/.build/qwen4-m2max"
uv run --locked python scripts/compile_qwen4_m2max.py --weights embedded --output "$run/embedded"
uv run --locked --extra inference evoninfer serve --qwen4-m2max-bundle "$run/embedded"
```

Choose `--weights buffered` and a fresh output directory to compare fixed dimensions with ordinary buffered draft weights. For measurements against standard evoninfer, run the same worker without a bundle. Keep authorization, checkpoint, context, reasoning level and inputs identical.

### Add a workload

Use a private capture directory and exercise the request paths you plan to serve. The capture records function names only. Each operator can add their own prompts, tool returns, concurrency and output lengths. These two commands in separate terminals reproduce the included agent workloads.

```sh
run="$PWD/.build/qwen4-m2max"
mkdir -p -m 700 "$run/capture"
EVONINFER_QWEN4_M2MAX_CAPTURE="$run/capture/kernels.txt" uv run --locked --extra inference evoninfer serve
```

```sh
run="$PWD/.build/qwen4-m2max"
api="http://127.0.0.1:18767/v1"
uv run --locked python scripts/recurrent_agent.py --url "$api" --seed 2609 --jobs 16 --effort low --compact-report --user-hint-width 32 --output "$run/recurrent.json"
uv run --locked python -m evoninfer.benchmark --url "$api" --jobs 8 --clients 4 --reference-lines 160 --seed 2621 --moe-mode 0 --output "$run/concurrent.json"
```

Stop the capture server with Ctrl-C. Merge its newly observed functions into a new local build.

```sh
uv run --locked python scripts/compile_qwen4_m2max.py --capture "$run/capture/kernels.txt" --weights embedded --output "$run/extended"
```

The archive is bound to the GPU, macOS build, base shaders and checkpoint layout. A mismatch rejects the worker at startup. An unseen pipeline in an otherwise valid bundle compiles on demand. Its first use increments `qwen4_m2max_archive_misses` in request measurements and engine diagnostics. Set `EVONINFER_QWEN4_M2MAX_STRICT=1` to make any miss an error. `qwen4_m2max_archive_hits` counts distinct newly created pipeline states and `qwen4_m2max_embedded` identifies the weight mode. To extend coverage, capture the additional requests, combine their function names and build a fresh bundle. To return to the default, restart the service with the bundle and capture variables unset.

The coefficient source and embedded archive contain local model values. Keep the directory private. The manifest's hashes detect corruption and mismatched versions. Load bundles built by a trusted operator.

## Check numerical equivalence

With the model owner stopped, the verifier acquires the same machine-wide model lock as the server. It runs the same binary twice, releases each worker before opening the next, and compares every generated token and both 248,320-element FP32 output vectors on four requests. The last request extends a previous conversation. The verifier exits with a failure if it detects any changed word, including a change in the sign of zero.

```sh
uv run --locked python scripts/check_qwen4_m2max.py --binary .build/native/bin/nano --bundle "$run/embedded" --output "$run/parity.json"
```

The verifier fixes the DFlash2 verification policy by disabling its timing-dependent early cut. Add `--adaptive-draft` to reproduce that part of the live serving policy, `--verify-cap 1` for a single-row target control, or `--strict` to require archival coverage of all four probes. A changed token, differing logits and a failed agent ticket are reported independently. [Benchmark protocol and results](qualification.md#qwen4-on-the-38-core-m2-max)
