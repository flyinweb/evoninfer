# Choosing a Qwen4 engine for a 16 GB Mac

The target is a **physical** 16 GiB Mac with 4 GiB reserved for macOS and
applications, a 12 GiB combined engine limit, one 32,768-token conversation
and a 4,096-token answer allowance. Agent correctness comes first. The rate
target is 30 output tokens per second across the three API calls, including
the cold prompt. A decode-only rate cannot establish that result.

## How routing works

[Mac profiles](../../src/evoninfer/mac_profiles.py) apply memory and device
constraints. Each eligible profile has an ordered list of
[local providers](../../src/evoninfer/engine/providers.py). A provider owns
its format, hardware probe, launcher and description. The first eligible
reviewed provider wins. Automatic Model setup includes its ID in the plan,
and bare serve resolves the same recommendation. Startup checks the selected
adapter again and records its ID in diagnostics and local self-check history.
Missing hardware or a changed reader fails startup. Manual paths keep their
format-specific validation. No downloaded code or arbitrary executable path
is accepted through the registry.

| Hardware policy | Automatic provider | What actually executes |
| --- | --- | --- |
| 16 GiB, 12 GiB budget | llama-cpp | IQ1_S, patched b13104, Metal with Splash PLE where available |
| 32 GiB, 24 GiB budget | llama-cpp | IQ2_XXS, patched b13104 with Metal and Splash PLE |
| 48 GiB, 36 GiB budget | nanoattention-metal | MLX affine Q4, target only |
| 64 or 96 GiB, 48 or 72 GiB budget | nanoattention-metal | MLX affine Q4 and a verified DFlash2 draft when installed |

These defaults assume the corresponding readers and Metal are available.
IQ1 and IQ2 use a 16K default window. The 32K studies exercise experimental
settings. The native Q4 service uses the NanoAttention worker, the inferd
library and EvonInfer session management. Its Q4 target alone occupies about
30 GiB on disk. No low-bit GGUF reader exists in this native Q4 path.

To specialize an existing profile, implement a provider in the source tree.
Probe actual capabilities and memory in addition to checking weight format.
Add the adapter to the registry and its ID to that profile's route only after
review. A separate weight format also needs a pinned download manifest,
admission checks, argument construction and a verified offline startup flow.
A probe is not a measured grade. Preserve the shared auth, process lease,
memory guard, per-user cache isolation, streaming, tools and local self-check.
A candidate must pass exact tool, edit, receipt and recall checks and show no
paired regressions on unseen workloads before latency breaks a tie. Never
rank two machines by unpaired vendor decode rates.

## Source screening on December 18, 2026

The [cold task ledger](experiments/mac16-quality-screen/attempts/20261218T152232Z-ad310f6f/cases.json)
uses 16 GiB planning on a 96 GiB M2 Max with a real 12 GiB engine guard.
The pinned IQ1 files occupy 19.81 GiB on SSD and IQ2 occupies 21.79 GiB.
The optional draft adds 0.75 GiB. These storage sizes are independent of the
guard. Host page cache and model staging were uncontrolled.

| Reader | Agent / Code | Agent prefill | Three-call Agent wall | API output tok/s | Sampled peak |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ1_S compact, 2,048 rows | pass / pass | 45.15 s | 47.09 s | 1.36 | 10.51 GiB |
| IQ1_S with GGUF DFlash2, 512 rows | pass / pass | 56.49 s | 58.95 s | 1.09 | 10.95 GiB |
| IQ2_XXS with Q8 KV, 256 rows | interrupted / skipped | unavailable | unavailable | unavailable | over 12 GiB |

Both passing Agent runs returned 64 tokens and began with 27,703 input tokens.
Draft acceptance counters were unavailable and the batch shapes differ. The
guard stopped IQ2 at 12,886,540,288 bytes, before its full demand was known.
Increasing the budget would change the experiment. See the
[decision record](experiments/mac16-quality-screen/review.json).

A separate [installed 0.7.0 usability run](experiments/mac16-quality-screen/installed-070-usability.json)
verified the two IQ1 shard hashes, streamed 42, and graded the tool result
and receipt at 16K on the same larger Mac. Its 12 GiB guard held. It does
not measure the cold 32K source profiles or qualify a new installer.

## Paired tool selection

In the [second screen](experiments/mac16-tool-screen/attempts/20261218T152908Z-0d80cbc1/cases.json)
both IQ1 arms passed the same 22 of 25 BFCL v4 multiple questions. Native
NanoAttention Q4 passed 21 of 25 with a 48 GiB budget. Both IQ1 arms lost
`multiple_24` and recovered `multiple_0` and `multiple_40` relative to Q4.
The stacks differ in parsing and templates. A single extra correct action on
a known subset cannot establish better general accuracy. The draft tied on
all 25 verdicts. Keep compact IQ1 as the provisional 12 GiB choice among
these arms based on the separate cold tasks. Leave production defaults
unchanged. [Decision](experiments/mac16-tool-screen/review.json)

To regrade with the two pinned BFCL files in `.build/matrix-bfcl`, run
`.venv/bin/python scripts/check_mac16_tools.py docs/performance/experiments/mac16-tool-screen/attempts/20261218T152908Z-0d80cbc1/cases.json`.
The check uses the exact request hashes and original possible answers.

## Full Splash baseline

The production PLE row store does not include the Splash execution engine.
The [upstream device check](https://github.com/incoai/splash/blob/dc47951c3e2b778f3acae00dfd598eaa1be59c1b/runtime/metal/DeviceCapabilities.cpp)
requires GPU family 9 and macOS 26.4 or later. Compiled against that exact
revision, the probe returned `apple_gpu_family_9_required` on this family 8
M2 Max running macOS 26.6.2. Preserve this exclusion. Do not spoof the device.

With a local checkout at the above revision, run the preflight from the
EvonInfer root. Set SPLASH to the root of the upstream checkout.

```sh
test "$(git -C "$SPLASH" rev-parse HEAD)" = dc47951c3e2b778f3acae00dfd598eaa1be59c1b
mkdir -p .build
clang++ -std=c++20 -I"$SPLASH/runtime" scripts/experiments/splash_device.mm \
  "$SPLASH/runtime/metal/DeviceCapabilities.cpp" -framework Metal \
  -framework Foundation -o .build/splash-device
.build/splash-device
```

On a qualifying device, commit a prospective plan before measurement. Pin
the draft revision, binary, target, OS and the two BFCL files used by
[the grader](../../scripts/measure_mac_tools.py). First provision the model,
draft and dependencies with network access. Use a fresh server and cache
for each quantization. The comparison client is restricted to loopback.

```sh
"$SPLASH/splash" serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S \
  --revision 252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c \
  --draft-revision "${DRAFT_REVISION:?pin the Splash draft}" \
  --max-memory 12G --max-context 32K --max-concurrent-requests 1
# In a second terminal, as the journal's declared command
.venv/bin/python scripts/screen_splash.py --quant UD-IQ1_S OUTPUT.json
```

Repeat with UD-IQ2_S. The [community observation](https://github.com/incoai/splash/discussions/1008)
used shorter prompts and different tasks. The peer screen checks the exact
served model, window, streamed arguments and tool grades. Splash reports
Metal allocation. Its limit cannot replace a combined process memory guard.
Measure the full process tree and swap separately before promotion.

[LiteRT-LM Q2 Compact](https://huggingface.co/blog/litert-community/qwen4-16gb-24gb-litertlm)
is another candidate. It needs a separate reader. The published M6 mini
results and M5 Max tool grades cannot be counted as local EvonInfer results.
The [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
quality reference places 14.03 decimal GB on the GPU alone in its published
configuration, already above this 12 GiB limit. Test a distinct offload plan
before admitting it.
