# Cold 32K prefill and long tool calls

These are development runs on one Apple M2 Max with 38 GPU cores and
96 GiB of unified memory. Profiles below 96 GiB simulate capacity selection
and enforce a real worker limit. They do not simulate a smaller Mac's SSD,
GPU, memory bandwidth, page cache or competing applications. No signed
application was measured.

The [frozen Agent and Code workloads](agent-code-32k.md) occupy a 32,768-token
window. The first requests have 27,703 and 27,761 tokens with IQ1_S. Each
reserves 4,096 output tokens. The model must call exactly one tool, report
the exact result as JSON and recall the result on the next user turn.
A code edit must also match the requested text exactly. Each task has its
own owner. Cold means **zero reused prompt tokens** after worker startup and
self-check. It does not imply an empty OS page cache.

## First prefill on the 16 GiB profile

The only scheduling change inside each comparison is the number of tokens
in the logical batch and physical microbatch. Both move together. The private
Metal worker uses GGUF UD-IQ1_S, a 64 MiB Splash PLE cache, compact prefill,
two recurrent states and one slot. The driver checks the live worker command.
The first order and reverse order have the same native binaries. The reverse
run also contains a Python formatting experiment scoped to IQ2_XXS.
The IQ1_S path never applies that guidance.

In the tables, prefill is the server component within the first API call.
First and follow-ups are client wall seconds through the final stream marker.
Follow-ups is the sum of two calls. The two hit counts are reused prompt
tokens. API throughput divides actual output tokens by all three request
times. It includes cold prefill, tokenization, tool generation and streaming.
Local grading, engine startup and self-check are outside this clock.

[Ascending order](experiments/qwen-32k-cold-batch/attempts/20261217T161234Z-6a492fcc/cases.json)

| Batch | Task | First input | First hit | Prefill s | First s | Follow-ups s | Follow-up hits | Output tok/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 512 | Agent | 27,703 | 0 | 49.84 | 50.55 | 1.23 | 27,735 / 27,788 | 1.24 |
| 512 | Code | 27,761 | 0 | 51.35 | 53.06 | 1.24 | 27,828 / 27,887 | 1.93 |
| 1024 | Agent | 27,703 | 0 | 49.21 | 49.84 | 1.03 | 27,735 / 27,788 | 1.26 |
| 1024 | Code | 27,761 | 0 | 49.89 | 51.22 | 1.13 | 27,828 / 27,887 | 2.01 |
| 2048 | Agent | 27,703 | 0 | 45.96 | 46.64 | 0.98 | 27,735 / 27,788 | 1.34 |
| 2048 | Code | 27,761 | 0 | 46.73 | 48.18 | 1.15 | 27,828 / 27,887 | 2.13 |

[Reverse order and exploratory larger batches](experiments/qwen-32k-cold-wide/attempts/20261217T163119Z-c01a6a97/cases.json)

| Batch | Task | First input | First hit | Prefill s | First s | Follow-ups s | Follow-up hits | Output tok/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2048 | Agent | 27,703 | 0 | 44.78 | 45.51 | 1.11 | 27,735 / 27,788 | 1.37 |
| 2048 | Code | 27,761 | 0 | 45.97 | 47.30 | 1.10 | 27,828 / 27,887 | 2.17 |
| 512 | Agent | 27,703 | 0 | 48.89 | 49.64 | 1.01 | 27,735 / 27,788 | 1.26 |
| 512 | Code | 27,761 | 0 | 50.60 | 51.89 | 1.28 | 27,828 / 27,887 | 1.97 |
| 4096 | Agent | 27,703 | 0 | 44.65 | 45.26 | 0.98 | 27,735 / 27,788 | 1.38 |
| 4096 | Code | 27,761 | 0 | 45.20 | 46.69 | 1.16 | 27,828 / 27,887 | 2.19 |
| 8192 | Agent | 27,703 | 0 | 44.26 | 44.88 | 0.99 | 27,735 / 27,788 | 1.40 |
| 8192 | Code | 27,761 | 0 | 45.24 | 46.57 | 1.27 | 27,828 / 27,887 | 2.20 |

All 14 tasks passed. The 2048-token batch cut combined first prefill by
**8.4%** in the ascending order and **8.8%** in the reverse order. Both
tasks improved in each run. Sampled engine memory rose from 10.41 to 10.50
GiB under a 12 GiB guard. For 4096 and 8192 the peaks were 10.62 and 10.86
GiB. Each saved less than 1.5% more prefill time relative to 2048 and has
only one observation. Keep 2048 for the first pilot. Run
`make perf-32k-cold-lint` to regrade the two comparisons.

### Distance to 30 output tokens per second

Across the two 2048 runs, 338 actual output tokens took 191.97 API seconds,
or **1.76 output tok/s**. Agent alone generated 128 tokens in about 94.2 s,
or **1.36 output tok/s**. The two cold inputs total 55,464 tokens per run.
At the observed 169 output tokens per run, a rate of 30 would leave 5.63
seconds for everything. Even if generation and transport took no time,
prefill would have to exceed 9,845 input tokens/s. Measured pooled prefill
is about 605 input tokens/s. First prefill accounts for 95.6% of API time.
This bound is specific to these short answers. Generating padding, running
a hidden prime or dropping repository text would change the experiment.
Do not substitute a warm decode or [shorter sustained workload](qwen-prefill.md)
for this metric.

For Agent alone the budget is tighter. At 64 actual output tokens the full
three-call job has **2.133 seconds**. With zero cost outside prefill this
already requires 12,986 input tok/s. Holding the other observed costs fixed
would leave only 0.468 and 0.295 seconds for the first prefill, or about
59,100 and 94,000 input tok/s respectively. These are conditional targets,
not measured rates. The cold lint recalculates both from the source ledgers.
This rules out a batch-size-only fix at the measured gains. Profile expert
matrix products and attention independently before spending more memory on
larger batches. Treat repository indexing or context selection as separate
workloads because they change which tokens reach the model.

### Run the cold prompt pilot

With the pinned IQ1_S weights and patched reader already installed, run

```sh
evoninfer serve --gguf-prefill cold-32k --total-mib 12288
```

This explicit source option uses one 32K slot and two checkpoints. Inspect
the startup report for a 2,048-token microbatch, 64 MiB PLE, compact prefill
and a 12 GiB engine guard. A 16 GiB Mac still needs 4 GiB outside that guard.
Do not add a draft, Recirculation or a manual microbatch override.
For repeated edits near the same repository tail, the separate
[branch-32k pilot](32k-prefill.md) retains four states with batches of 512.
Omit both overrides for normal hardware selection. The paired study used an
instrumented launcher to verify the actual Metal process arguments.

A separate direct CLI smoke test ran the command above in a fresh temporary
home on the 96 GiB reference machine. Startup self-check passed. The running
reader reported 2,048 for both batch sizes and two checkpoints. It streamed
a short answer, then passed both frozen tasks with zero first hits.
This checks usability only.

### Qualify a physical 16 GiB Mac

After installing the patched reader and IQ1_S weights, run
`make perf-32k-physical`. The [physical protocol](experiments/qwen-32k-physical/plan.json)
checks macOS hardware before allocating a journal attempt. It launches two
independent private servers with the real CLI. It does not change hardware
detection or the reader's context ceiling. Both Agent runs must independently
achieve 30 output tok/s with cold inputs. Both Code tasks must also pass.
Inspect the recorded cases and memory guard even if the measurement command
exits successfully. Recording a failed target is a valid experiment.
The reference Mac fails this hardware preflight as intended. After review,
run `make perf-32k-physical-lint PHYSICAL_ATTEMPT=path/to/attempt` to check
the receipt, regrade the original streams and enforce the target.

## A separate correctness bug on long Q4 restores

The native engine resets its sequence position to zero before restoring
cached state. Its buffers can shrink back to 4,096 positions. Older code
unpacked one delta, then grew the sequence buffers as each subsequent page
arrived. Growth copies only committed rows. The position is committed at the
**end** of restore, so growing midway could discard already restored KV rows.

The fix reserves space for the complete match before writing the first delta.
The cursor stays at zero until restoration completes. It does not increase the
configured window or allocate the maximum window on a miss. The Metal test in
`kernel_tests.zig` checkpoints 4,096 tokens and a further 32, resets and
restores both pages, then compares all 64 logits after another token with an
uninterrupted run. The old implementation diverged at index zero. The same
test on the fix matched bit for bit. The existing cartridge check is separate.

On the [original binary](experiments/qwen-32k-grounding/attempts/20261217T162928Z-c92f9283/cases.json),
the cold action passed. All six subsequent actions emitted text instead
of a tool call. On the [rebuilt binary](experiments/qwen-32k-restore/attempts/20261217T163933Z-0eed3698/cases.json)
the cold action and all six repeated actions used the correct tool and
argument. The first input hash was unchanged. Each repeat reused 26,624 of
27,703 tokens. Run `make perf-32k-restore-lint` to verify that distinction.

The seven styles differ **after** the action. Only three completed the JSON
and recall steps in the rebuilt diagnostic. Two gave the ticket ID instead of
a field from the tool. Two refused the last request. The restore fix does not
explain failures on cold prompts or on the target-only path without native
DFlash2 checkpoints. Treat result formatting and recall as separate problems.

## Full matrix and separate replay tests

The [initial sweep](experiments/agent-code-32k/review.json) passed 6/10 tasks.
The [first boundary cue](experiments/qwen-32k-tool-context/review.json) passed
7/10. Changes between sweeps include the engine and prompt renderer. A
difference in counts cannot isolate their individual effects.

### First sweep with a quotation reminder

The constant reminder followed the first tool group. It contained no task
values. Both 64 GiB arms passed. On 96 GiB the model found the right record
and returned the right JSON, then refused to repeat the receipt. The 32 GiB
edit added four spaces at the start of both arguments. We retained both
failures and rejected all three [IQ2 formatting cues](experiments/qwen-32k-format-render/review.json).
The grader never strips indentation or repairs a model response.

[Full case ledger](experiments/qwen-32k-data/attempts/20261217T165553Z-fb926a26/cases.json) · [Plan](experiments/qwen-32k-data/plan.json) · [Review](experiments/qwen-32k-data/review.json)

The 16 GiB row deliberately uses the automatic 512 batch for continuity with
the original five-arm test. The cold pilot is measured separately above.
First and follow-up times use the same definitions as the prefill tables.
A failed row has no useful throughput. A missing turn is never counted as a zero-second answer.

| Tier and path | Task | First input | First hit | Prefill s | First s | Follow-ups s | Follow-up hits | Output tok/s | Peak GiB | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 64 target | Agent | 27,703 | 0 | 49.39 | 49.88 | 1.00 | 27,736 / 27,832 | 1.20 | 33.87 | Pass |
| 64 target | Code | 27,761 | 0 | 52.75 | 53.89 | 1.01 | 27,829 / 27,931 | 1.86 | 33.87 | Pass |
| 64 auto | Agent | 27,703 | 0 | 53.89 | 54.53 | 0.90 | 27,736 / 27,832 | 1.10 | 34.79 | Pass |
| 64 auto | Code | 27,761 | 0 | 55.82 | 57.48 | 1.03 | 27,829 / 27,931 | 1.74 | 34.79 | Pass |
| 96 auto | Agent | 27,703 | 0 | 53.91 | 54.65 | — | 27,736 / 27,832 | — | 51.66 | incorrect recall |
| 96 auto | Code | 27,761 | 0 | 55.58 | 56.99 | 1.11 | 27,829 / 27,931 | 1.76 | 51.66 | Pass |
| 32 auto | Agent | 27,703 | 0 | 55.60 | 56.23 | 1.01 | 27,735 / 27,788 | 1.12 | 12.38 | Pass |
| 32 auto | Code | 27,761 | 0 | 56.99 | 58.64 | — | — | — | 12.38 | wrong edit |
| 16 auto | Agent | 27,703 | 0 | 49.18 | 49.80 | 0.95 | 27,735 / 27,788 | 1.26 | 10.41 | Pass |
| 16 auto | Code | 27,761 | 0 | 50.63 | 51.97 | 1.08 | 27,828 / 27,887 | 1.98 | 10.41 | Pass |

### Shorter format cue and long restores

[Full case ledger](experiments/qwen-32k-replay/attempts/20261217T170901Z-2c77713f/cases.json) · [Plan](experiments/qwen-32k-replay/plan.json) · [Review](experiments/qwen-32k-replay/review.json)

The next build used one shorter, fixed instruction to treat tool results as
data and preserve the requested format. The renderer adds it once after the
first complete group of tool responses when tools are available, reasoning
is off and the history reaches 16,384 tokens. It skips the insertion if the
full output reserve would no longer fit. Neither tool text nor expected
answers enter the instruction.

The original gate passed **9/10** cold tasks. It remains red on the
IQ2_XXS edit. All six Q4 primary tasks and eight additional Q4 replays
passed their separate checks. Use `make perf-32k-lint` for the original
matrix and `make perf-32k-replay-lint` for the Q4 rule. Do not interpret
these repetitions as independent restarts, a broad agent quality score
or a DFlash2 speed comparison. The same two inputs were used during
development.

| Tier and path | Task | First input | First hit | Prefill s | First s | Follow-ups s | Follow-up hits | Output tok/s | Peak GiB | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 64 target | Agent | 27,703 | 0 | 49.42 | 49.91 | 0.96 | 27,736 / 27,817 | 1.20 | 33.88 | Pass |
| 64 target | Code | 27,761 | 0 | 51.66 | 52.64 | 1.09 | 27,829 / 27,916 | 1.90 | 33.88 | Pass |
| 64 auto | Agent | 27,703 | 0 | 53.87 | 54.51 | 0.84 | 27,736 / 27,817 | 1.10 | 34.79 | Pass |
| 64 auto | Code | 27,761 | 0 | 55.54 | 57.07 | 0.94 | 27,829 / 27,916 | 1.76 | 34.79 | Pass |
| 96 auto | Agent | 27,703 | 0 | 52.83 | 53.47 | 0.91 | 27,736 / 27,817 | 1.12 | 51.67 | Pass |
| 96 auto | Code | 27,761 | 0 | 54.53 | 55.97 | 0.92 | 27,829 / 27,916 | 1.79 | 51.67 | Pass |
| 32 auto | Agent | 27,703 | 0 | 55.70 | 56.37 | 1.29 | 27,735 / 27,788 | 1.11 | 12.38 | Pass |
| 32 auto | Code | 27,761 | 0 | 57.07 | 58.46 | — | — | — | 12.38 | wrong edit |
| 16 auto | Agent | 27,703 | 0 | 48.82 | 49.48 | 1.03 | 27,735 / 27,788 | 1.27 | 10.41 | Pass |
| 16 auto | Code | 27,761 | 0 | 50.14 | 51.43 | 1.27 | 27,828 / 27,887 | 1.99 | 10.41 | Pass |

#### Warm repetitions only

Each row is a complete three-turn repetition. Each pair followed the
corresponding cold task on the same runtime and owner. The minimum for the
first restore is 24,000 tokens. Repetitions cannot replace failed cold
attempts or count toward the cold performance target.

| Tier | Task | Repeat | First hit | First s | Follow-ups s | Output tokens | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| 64 | Agent | 1 | 26,624 | 3.15 | 0.91 | 61 | Pass |
| 64 | Agent | 2 | 26,624 | 3.33 | 0.83 | 61 | Pass |
| 64 | Code | 1 | 26,624 | 4.29 | 0.94 | 102 | Pass |
| 64 | Code | 2 | 26,624 | 4.19 | 1.09 | 102 | Pass |
| 96 | Agent | 1 | 26,624 | 3.43 | 0.82 | 61 | Pass |
| 96 | Agent | 2 | 26,624 | 3.19 | 0.91 | 61 | Pass |
| 96 | Code | 1 | 26,624 | 4.05 | 0.93 | 102 | Pass |
| 96 | Code | 2 | 26,624 | 4.26 | 0.92 | 102 | Pass |

### A changed ticket with changing results

The [separate probe](experiments/qwen-32k-fresh-result/plan.json) used a new
release and ticket after the renderer choice. Three requests began with
identical input under one owner on each adaptive Q4 profile. Only after
each correct tool call did the client supply its new status and receipt.

| Result | Required receipt | 64 GiB profile | 96 GiB profile | Initial hit on each |
|---|---|---|---|---:|
| Pending | `f5d6acd5600a` | Pass | Pass | 0 |
| Failed | `05413a10743c` | Pass | Pass | 26,624 |
| Passed | `340b55198641` | Pass | Pass | 26,624 |

All six tasks returned the current JSON and repeated the current receipt
on the next turn. This is one additional synthetic ticket. It checks stale
answers under prefix reuse and does not change the five-arm score.

[Case ledger](experiments/qwen-32k-fresh-result/attempts/20261217T172113Z-3d12d4a4/cases.json) · [Review](experiments/qwen-32k-fresh-result/review.json)
