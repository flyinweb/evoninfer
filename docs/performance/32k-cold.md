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
