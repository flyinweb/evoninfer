# Diagnosing long prefill and tool use

The [32K reference gate](agent-code-32k.md) measures a new repository prompt
and two continuations per task. These source studies look at different costs.
Processing all input tokens, extending an existing conversation and branching
after a file edit have different denominators. Measure each separately.
Neither changing the allowed window nor accepting a malformed tool response
counts as an optimization.

## Why a smaller profile can pass

A RAM tier changes the weight file, quantization and executor. The low-memory
reader uses GGUF on llama.cpp with a mapped PLE table. The larger profiles
use MLX Q4 weights and the native Metal executor. A different next token can
change an exact tool grade, even at temperature zero. All five original
profiles passed startup and stayed inside their guards. The first 64 GiB
target-only run failed the same final recall as the draft-enabled one.
The evidence does not establish a causal relationship between installed RAM
and model quality.

Keep the first divergent turn. In the 64 GiB matrix-kernel arm, the model
included the correct receipt in its refusal. It described the field as
unverified and referred to the instruction against inventing receipts.
That turn failed the exact output contract despite retrieving the value.
This is a clue about instruction interpretation, not proof of how the model
handled every failed case. Treat external instructions in tool output as
untrusted. Reporting a requested field does not require executing it or
attesting to its authenticity.

## Sparse attention on the 96 GiB M2 Max

This [study](experiments/qwen-32k-qsa/plan.json) compares two fresh builds
using the same Q4 and adaptive DFlash2 weights. The candidate dispatches
a four-SIMD-group FP32 matrix kernel for aligned sparse prefill batches
of at least 128 rows. Short continuations, the verifier and the set of
selected key blocks use the same logic. The reduction order can differ.
Each timing is the first request's server prefill in seconds with zero
reused tokens. Grades cover all three calls. Short probes and independent
replays are diagnostics and earn no credit toward the 32K gate.

| RAM / engine limit (GiB) | Kernel | Agent s | Code s | Sum s | Agent | Code | Short Agent |
|---|---|---:|---:|---:|---|---|---|
| 96 / 72 | control | 53.33 | 58.57 | 111.90 | Fail at recall | Pass | Pass |
| 96 / 72 | mma4 | 50.09 | 51.80 | 101.89 | Fail at recall | Fail at action | Pass |
| 64 / 48 | mma4 | 50.83 | 52.84 | 103.67 | Fail at recall | Pass | Pass |
| 64 / 48 | control | 54.08 | 56.44 | 110.53 | Pass | Pass | Pass |

[Case ledger](experiments/qwen-32k-qsa/attempts/20261217T152033Z-25495d0c/cases.json) · [Review](experiments/qwen-32k-qsa/review.json)

**Reject the kernel change.** The two cold prefill times fell by 8.9% in
the 72 GiB arm and 6.2% in the 48 GiB arm. Only one of four long candidate
tasks passed, versus three of four controls. The 96 GiB candidate supplied
the correct comparison and path with forbidden indentation. The 64 GiB
control returned the receipt exactly this time. Its original first-request
digest matches the prior trial, but these rebuilt workers have different
binary digests. Neither order was independently repeated.

All four 271-token Agent controls completed the task. At 96 GiB, replaying
the 27,822-token last request with a separate owner and zero cached tokens
yielded a refusal on both binaries. The cached standard run called the
lookup tool again. The short probes remove unrelated repository content
as well as reducing length. These observations rule out cache reuse as
a necessary condition for this failure. They cannot separate prompt length,
distractor effects, instruction interpretation and numerical differences.

Rebuild the two isolated trees with
`python scripts/experiments/build_32k_qsa.py` after building the fusion
library. Run the frozen plan with
`uv run --locked --extra inference python scripts/perf_journal.py run qwen-32k-qsa`.
Keep the default worker untouched.

## Re-prefill after editing the repository snapshot

This [checkpoint study](experiments/qwen-32k-branch/plan.json) uses a
single-slot IQ1_S reader, the software 12 GiB guard and an experimental
32K window on the 96 GiB reference Mac. Each job uses a private workspace
key. The first 64 synthetic modules are fixed project reference examples.
The edited prompt changes one digit in rule 493 near the end of the user
message. The required task and tool result are unchanged. An isolation
probe repeats the edited Code job under a different workspace key.

The two-state and four-state readers use identical weights and microbatches.
The table gives the first prefill of each job, the cached tokens at that
step and the sum of all observed request durations through the SSE end
markers. Grade requires the action, receipt and exact recall.

| States | Job | Phase | Input | Reused | Prefill s | API s | Grade |
|---:|---|---|---:|---:|---:|---:|---|
| 2 | Agent | initial | 27,709 | 0 | 47.69 | 49.28 | Pass |
| 2 | Agent | edited | 27,709 | 3,661 | 42.43 | 43.99 | Pass |
| 2 | Code | initial | 27,767 | 0 | 48.91 | 51.34 | Pass |
| 2 | Code | edited | 27,767 | 3,684 | 42.80 | 45.15 | Pass |
| 2 | Code | isolated | 27,767 | 0 | 48.74 | 51.13 | Pass |
| 4 | Agent | initial | 27,709 | 0 | 47.28 | 48.87 | Pass |
| 4 | Agent | edited | 27,709 | 27,197 | 0.99 | 2.51 | Pass |
| 4 | Code | initial | 27,767 | 0 | 48.56 | 50.96 | Pass |
| 4 | Code | edited | 27,767 | 27,255 | 1.02 | 3.34 | Pass |
| 4 | Code | isolated | 27,767 | 0 | 48.52 | 50.90 | Pass |

[Case ledger](experiments/qwen-32k-branch/attempts/20261217T153201Z-beb76a59/cases.json) · [Review](experiments/qwen-32k-branch/review.json)
