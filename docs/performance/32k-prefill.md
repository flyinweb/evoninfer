# Diagnosing long prefill and tool use

The [32K reference gate](agent-code-32k.md) measures a new repository prompt
and two continuations per task. These source studies look at different costs.
Processing all input tokens, extending an existing conversation and branching
after a file edit have different denominators. Measure each separately.
Neither changing the allowed window nor accepting a malformed tool response
counts as an optimization.

See [cold 32K prefill and native restore correctness](32k-cold.md) for the
subsequent empty-cache measurements and the cross-page regression.

## Why a smaller profile can pass

A RAM tier changes the weight file, quantization and executor. The low-memory
reader uses GGUF on llama.cpp with a mapped PLE table. The larger profiles
use MLX Q4 weights and the native Metal executor. A different next token can
change an exact tool grade, even at temperature zero. All five original
profiles passed startup and stayed inside their guards. The first 64 GiB
target-only run failed the same final recall as the draft-enabled one.
The evidence does not establish a causal relationship between installed RAM
and model quality.

The [original sweep](experiments/agent-code-32k/attempts/20261217T140520Z-831987b4/cases.json)
used one physical 96 GiB M2 Max. The smaller tiers change selection and
enforce real worker limits. They cannot reproduce the amount of physical
RAM available to macOS for its file cache.

| Selected tier | Weights and draft | Peak / guard (GiB) | Agent | Code |
|---|---|---:|---|---|
| 16 | IQ1_S | 10.41 / 12 | Pass | Pass |
| 32 | IQ2_XXS | 12.38 / 24 | Pass | Indented patch |
| 64 | Q4 | 33.86 / 48 | Refused recall | Pass |
| 64 | Q4 + DFlash2 | 34.78 / 48 | Refused recall | Pass |
| 96 | Q4 + DFlash2 | 51.66 / 72 | Called a tool instead of returning JSON | Pass |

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
32K window on the 96 GiB reference Mac. Initial and edited jobs share one
private workspace key per arm. The first 64 synthetic modules are fixed
project reference examples.
The edited prompt changes one digit in rule 493 near the end of the user
message. The required task and tool result are unchanged. An isolation
probe repeats the edited Code job under a different workspace key.

The two-state and four-state readers use identical weights and microbatches.
The table gives the first prefill of each job, the cached tokens at that
step and the sum of all observed request durations through the SSE end
markers. Grade requires the action, receipt and exact recall.

| States | Job | Phase | Input | Reused | Prefill s | API s | Grade |
|---:|---|---|---:|---:|---:|---:|---|
| 2 | Agent | initial | 27,709 | 0 | 46.45 | 48.00 | Pass |
| 2 | Agent | edited | 27,709 | 3,661 | 42.16 | 43.68 | Pass |
| 2 | Code | initial | 27,767 | 0 | 48.72 | 51.15 | Pass |
| 2 | Code | edited | 27,767 | 3,684 | 42.79 | 45.14 | Pass |
| 2 | Code | isolated | 27,767 | 0 | 49.02 | 51.42 | Pass |
| 4 | Agent | initial | 27,709 | 0 | 47.56 | 49.13 | Pass |
| 4 | Agent | edited | 27,709 | 27,197 | 1.02 | 2.58 | Pass |
| 4 | Code | initial | 27,767 | 0 | 48.58 | 51.00 | Pass |
| 4 | Code | edited | 27,767 | 27,255 | 1.02 | 3.59 | Pass |
| 4 | Code | isolated | 27,767 | 0 | 48.89 | 51.27 | Pass |

[Case ledger](experiments/qwen-32k-branch/attempts/20261217T154000Z-5b8e4054/cases.json) · [Review](experiments/qwen-32k-branch/review.json)

In the tracked repeat, both readers passed all five jobs. Initial prefill
totaled 95.17 s with two checkpoints and 96.14 s with four. The two edited
prompts took 84.94 s and 2.04 s respectively, a 97.6% reduction. The four
jobs excluding the isolation probe delivered 338 completion tokens per arm.
Their API times fell from 187.97 s to 106.29 s (43.5% less time), or 1.80
and 3.18 output tok/s including prefill. Sampled engine peaks were
10.41 and 10.54 GiB. Neither arm reused tokens on the separate workspace's
first request.

The [initial run](experiments/qwen-32k-branch/attempts/20261217T153201Z-beb76a59/cases.json)
had a new checker outside Git at launch. Its 85.23 s and 2.00 s
edited totals are diagnostic only. The table uses the complete tracked
repeat. The independent 32K reference gate remains unchanged.

The two edited jobs alone delivered 169 tokens in 6.17 s
(27.40 output tok/s including re-prefill). Keeping all four jobs, 30 output
tok/s would require finishing in 11.27 s. Even if all later steps were free,
the initial prompts alone exceeded that time by a factor of 8.5. This
bound applies only to this short-answer mix. Prioritize first prefill in
a separate study and report the cold fraction for any sustained workload.

The two-state eviction policy protects a shared entry and a moving tail.
After the receipt and recall, the useful point just before this edit can
be gone. Four entries retain more history here. The reader still compares
actual tokens and the gateway still isolates owners. The four-entry policy
can evict an early shared anchor on longer or more divergent histories.
Measure these separately before changing any default. Both runs use the
same arm order and synthetic edit. A physical 16 GB Mac can experience
different SSD and memory pressure. No installer was measured.

To reproduce in a clean source checkout with the matching worker and
weights, run the journal and pass its new attempt directory to the grader.

```sh
uv run --locked --extra inference python scripts/perf_journal.py run qwen-32k-branch
make perf-32k-branch-lint BRANCH_32K_ATTEMPT=path/to/attempt
```

### Try the experimental reader from source

On a Mac with the patched Metal reader and a verified IQ1_S snapshot in
the local library, stop the existing model owner and run the following.

```sh
evoninfer serve --gguf-prefill branch-32k --total-mib 12288
```

The timed journal used a study driver to set the two checkpoint counts.
This CLI option exposes the four-state configuration separately.
No timing in this report is attributed to the later CLI build. A separate
functional check of that command on the physical 96 GiB Mac verified
the live worker arguments, startup receipt, a streamed answer, both initial
jobs and both edited jobs. The first requests started with zero hits.
The edits reused 27,197 Agent tokens and 27,255 Code tokens. All four
jobs passed the three-turn rubric with the 12 GiB guard active.

The explicit flag selects one 32,768-token slot, four recurrent checkpoints,
512-token compact batches and 64 MiB of Splash PLE. The example uses a
12 GiB engine limit. Leave at least 4 GiB for macOS and applications.
A missing capability, incompatible explicit option or inadequate budget
blocks startup. The ordinary memory guard and startup probes still apply.
Check **Engine at test time** in the startup report for the active window,
experimental flag and checkpoint count. Passing the short startup check
does not qualify a long workload.

Work supplies a cache key automatically. For a direct client, keep the same
`prompt_cache_key` within a private workspace, retain the system and tool
definitions and send the complete updated messages. Different workspaces
should use different keys. Keep untrusted repository content in user or
tool messages. The synthetic split in this benchmark is specific to its
fixture. Stop the process and restart without the flag to restore automatic
selection. This option does not modify saved preferences or the installer.
