# Agent and Code at 32K

Use this study to assess the ability to finish an interactive task near the
context limit. A startup probe and a fast decode sample do not establish this.
The [frozen protocol](experiments/agent-code-32k/plan.json) applies to new Agent
and Code performance evaluations. It leaves the historical short workloads and
the daily installer checks intact.

## What qualifies

- Set the **active** window to exactly 32,768 tokens, with one conversation
  and one client. Require an actual 27,500–28,672 prompt tokens per turn,
  including the template, tools and history. Reserve 4,096 tokens for the
  response on *every* request. The reservation is capacity, never throughput.
  Reject a silently shortened prompt, an incomplete stream or a missing usage
  record. The user does not need to generate 4,096 tokens.
- **Agent** finds a billing CI ticket in a synthetic repository, calls the
  correct read tool with its exact argument, returns the status and tool
  receipt as JSON, then recalls the receipt on a separate user turn.
- **Code** finds a boundary condition among hundreds of similar functions.
  Require a single exact path, old line and replacement line. Apply the edit
  in memory, check the complete diff, return the result and recall its receipt.
  No generated code is executed. This narrow fixture does not measure general
  repository engineering or multi-file repair.
- Both tasks must pass in full. No retries, truncated completions, partial
  credit for a correct first tool call or averaging away an unsuccessful arm.
  Each stream must finish with the expected reason and a complete SSE end
  marker. Check the live engine settings, startup receipt and memory guard.
  The reference sweep must retain all five arms.

See the [follow-up prefill studies](32k-prefill.md) and [cold prompt results](32k-cold.md)
for paired observations and failure analysis.

The [latest reviewed matrix](iq2-spacing.md#cold-tasks-and-separate-warm-restores)
is the default evidence for `make perf-32k-lint`. All ten cold tasks passed.
A separate `make perf-32k-replay-lint` verifies six cold Q4 passes, eight
warm Q4 repeats and the IQ2 Agent and opposite edit contracts from the
same sweep. These are source results on a 96 GiB host. Physical 16 GiB
testing remains separate.

## Read the timings

The service loads the weights and runs its normal self-check before the timed
requests. The first request of each task uses a distinct synthetic user and
a new long prompt. “Cold” here refers to **prompt state**. The OS file cache
and running model can already be warm. The next two requests append a tool
observation and a user follow-up. Inspect their own prompt and reuse counts.
The first visible event for a tool is the complete tool call as delivered to
the client. It can arrive well after the first internal decode step.

Report first request, follow-up sum, prompt prefill, decode time, reused
tokens and sampled memory separately. Divide the sum of actual completion
tokens by the sum of all three client request durations for API throughput.
This includes tokenization, prefill, generation and streaming through the end
marker. Startup and the local grader are excluded. A rejected task can help
diagnose latency but cannot establish useful throughput. The 30 tok/s target
on a physical 16 GB Mac needs correct tasks and physical measurements.

## Reproduce on a Mac

Use a prepared source checkout with the matching local weights and worker.
Provision dependencies first. The run uses a private temporary home, a
loopback listener and the local model library. Close any other model owner
before starting. It will not fetch model weights.

```sh
make perf-32k-local
```

The local command tests the installed 16, 32, 64 or 96 GiB capacity and prints
the new ledger path under `.build/performance`. The 16 and 32 GiB runs
raise the disk-backed reader ceiling to 32K only inside the isolated study
process. The experiment keeps the ordinary memory guard. Do not assume those
configurations are available in the shipped app.

For a registered reference sweep on the 38-core 96 GiB M2 Max, use the journal
after committing the plan and review every attempt before making a claim.

```sh
uv run --locked --extra inference python scripts/perf_journal.py run agent-code-32k
make perf-32k-lint AGENT_32K_EVIDENCE=path/to/cases.json
```

`make perf-lint` includes the 32K gate. It reads evidence without loading
a model. Short smoke tests and routine builds remain separate. A completed
measurement can contain failed tasks. The journal accepts an honest review
of those failures while the 32K qualification gate still rejects them.

## Interpreting the 16 GB target

The [earlier restart study](experiments/qwen-prefill-sustained/review.json)
used a short working set and a software budget. Its throughput does not
predict 32K performance. Keep the 16K protocol frozen as a control. For a
32K candidate, first pass both long tasks on a physical 16 GB Mac, then
measure sustained work with repeated long prefixes, independent seeds,
key isolation and a worker restart. Include model reload and state restore
in that sustained test. Report useful tokens per second and correct tasks
per minute together. A fast warm turn cannot offset a failed task.

A larger context setting alone cannot qualify an engine. Check the prompt
length reported by the server on every turn, including after cache restore.
A prompt of 32,768 *input* tokens with a 4,096-token output allowance would
need at least 36,864 total tokens and is outside this study.

## 16 GB service targets and exact 1K increments

Use these three checks together on the same inference profile. The older
cold-inclusive throughput study remains a separate challenge.

| Check | Denominator | Pass condition |
| --- | --- | --- |
| Typed tool selection | 200 requested first actions | At least 186 correct names and typed arguments. Separately require 30/30 complete abstentions, no reader errors or truncations. |
| Cold responsiveness | Each new 32K request on a running, preconditioned service through the first complete action and stream terminator | At most 44 seconds for each, with zero initial prefix hits. Exclude launch, first weight load and warmup. |
| Returning work | One additional request per task after a verified action and tool receipt | Exactly 1,024 new input tokens. More than 30 completed output tokens per API second in **every** case, including incremental prefill and stream completion. |

The [fixture](../../scripts/mac16_delta_cases.py) uses a 32,768-token **window**.
The original cold prompts use 27,703 Agent and 27,761 Code tokens. Keep
4,096 output positions free. Each incremental history starts separately at
27,502 input tokens so the update fits. Require the original tool receipt
and all 20 ordered bindings, rejecting duplicate JSON keys. Cold and warm
fixtures have different archive boundaries. Never time the shorter fixture
as the original cold task. The speed score excludes input tokens and earlier
turns. A short response may fall below 30 even with fast decode.

Run `make perf-mac16-replay` with the pinned local BFCL fixtures for the
latest single-process study. Run `make perf-mac16-target-lint` for strict
acceptance. The latter also requires an independent repetition. Pass both
attempt directories in a space-separated `MAC16_PROFILE` value to regrade
a repetition. The checker requires matching input digests and runtime,
different service IDs, exact visible output parity and per-job thresholds
in every run. It counts tool correctness separately for each process.
These research checks remain outside daily release usability checks.

The [steady-service driver](../../scripts/measure_stable_mac16.py) completes
an independent long request with its own owner before starting either
scored history. The [grader](../../scripts/check_stable_mac16.py) checks
the warmup fingerprint, stream completion, sequence and zero cache hits.
Keep readiness and warmup times as diagnostics only. Neither a cached
primer for the scored content nor a command that starts the server and
immediately times its first inference qualifies.

### Uncached requests on an established service, 2026-12-20

A cold request starts when the client submits an unseen history to an
already running service. The interval ends at the complete first tool call
and SSE terminator. Before starting the timer the client requires a completed
27,841-token color-list request under an unrelated owner. Both scored
histories have zero prefix hits. The 32,768-token window holds 27,703 Agent
or 27,761 Code input tokens with 4,096 tokens reserved for generation.
These measurements do not establish latency for 32,768 input tokens.

For the two continuation checks the client constructs separate histories,
verifies an action and its receipt, and appends exactly 1,024 new input
tokens. The rate counts only output tokens over the entire incremental
request, including prefill. All timings below come from private source builds
on a 38-core, 96 GiB M2 Max with simulated 16 GiB selection and an enforced
12 GiB engine budget. A real 16 GiB Mac can have very different file-cache
behavior. The signed client has not been qualified by this study.

| Reader and matrix dispatch | Agent cold | Code cold | Agent 1K tok/s | Code 1K tok/s | Exact parity |
| --- | ---: | ---: | ---: | ---: | --- |
| [Stock 2,048](experiments/mac16-stable-stock/audit.json) | 47.62 s | 50.06 s | 37.45 | 37.35 | Yes |
| [2,048 and 1,024](experiments/mac16-stable-mma/audit.json) | 42.34 s | 41.49 s | 36.55 | 38.18 | No |
| [4,096 batch, long rows only](experiments/mac16-long-mma/audit.json) | 44.19 s | 46.26 s | 36.25 | 36.59 | Yes |
| [Only full 2,048 batches](experiments/mac16-mma-profile/audit.json) | 47.43 s | 49.95 s | 34.55 | 36.13 | No |

The [eight-head kernel](../../native/evon-ple/sparse_mma.metal) reuses each
sparse key and value among sibling query heads. The [isolated probe](experiments/mac16-mma-kv/review.json)
measured a 60% reduction for that operation alone. All selected positions
remain visible. Different reduction orders can still change a token. The
first 2,048 variant produced correct fields with less JSON whitespace
(318 instead of 360 tokens), which fails exact parity. A separate
[aligned-load experiment](experiments/mac16-mma-pairs/review.json) did
not clear the 10% threshold. No profile is enabled by these measurements.

The [same-process tool screen](experiments/mac16-mma-profile/review.json)
scored 187/200 typed calls (93.5%). All verdicts matched the stock reader.
The separate irrelevance cohort recorded 21/30 complete abstentions, 5 raw unwanted actions and 5 truncations, with one case in both categories. No proposed action
was executed. The candidate fails strict acceptance. The 1K rates apply to
these two specific continuations. No sustained minimum has been established.

### Source observations on 2026-12-19

The 38-core M2 Max had 96 GiB, simulated 16 GiB selection and a real 12 GiB
engine guard. The [typed-call ledger](experiments/mac16-serial-actions/audit.json)
scored 187/200 but only 21/30 complete abstentions. Five raw unwanted actions
and five truncations overlap on one case. No tools were dispatched on these
negative examples. Keep this experimental policy out of automatic routing.

| Source run | Service ready | Launch through Agent action | Agent / Code cold action | Agent / Code 1K output tok/s |
| --- | ---: | ---: | ---: | ---: |
| [2,048 control](experiments/mac16-delta-2048/audit.json) | 17.17 s | 78.62 s | 61.45 / 68.25 s | 34.66 / 33.55 |
| [4,096 diagnostic](experiments/mac16-delta-4096/audit.json) | 17.06 s | 69.04 s | 51.98 / 55.90 s | 34.42 / 32.93 |
| [2,048 paired verification](experiments/mac16-delta-paired/audit.json) | 11.43 s | 67.05 s | 55.62 / 58.98 s | 35.62 / 32.55 |

Every process started with an empty verification database. The service checked
the stock GGUF files, then the isolated harness selected the journal-pinned
expert refit. Filesystem cache, background load and thermals were uncontrolled.
CPU-intensive tests overlapped the control. Do not attribute cold request
differences to batch size or combine the fastest stages across runs.

[Integrity crossover](experiments/mac16-shard-start/review.json) measured
only the two pinned IQ1_S files. Two simultaneous full digest checks saved
4.89–5.06 seconds across both orders. A valid receipt already took about
one millisecond. This optimization targets a first check and leaves ordinary
receipt hits unchanged. [Metal GDN expansion](experiments/mac16-gdn-loop/review.json)
preserved all checked state but missed its speed threshold and remains isolated.

## Original reference run on 2026-12-17

One source build on a 38-core M2 Max with 96 GiB. Only the 96 GiB row
uses the installed capacity. The other rows change the RAM input to
profile selection and enforce the listed engine limit on this same Mac.
The peak is the engine guard sample for the whole arm, in GiB. It does
not measure total system pressure on a smaller machine.

[Source plan](experiments/agent-code-32k/plan.json) · [Run ledger](experiments/agent-code-32k/attempts/20261217T140520Z-831987b4/cases.json) · [Review](experiments/agent-code-32k/review.json)

| RAM / limit | Profile | Peak | Task | Grade | First API s | First prefill s | Follow-ups s | Decode total s | Reused tokens by follow-up | Output tok/s |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| 64 / 48 | Q4 | 33.86 | Agent | Fail at recall | 49.90 | 49.39 | 0.73 | 0.92 | 27,736 / 27,789 | — |
| 64 / 48 | Q4 | 33.86 | Code | Pass | 56.41 | 55.37 | 0.93 | 1.58 | 27,829 / 27,888 | 1.78 |
| 64 / 48 | Q4 + DFlash2 | 34.78 | Agent | Fail at recall | 58.83 | 58.13 | 0.90 | 1.24 | 27,736 / 27,789 | — |
| 64 / 48 | Q4 + DFlash2 | 34.78 | Code | Pass | 68.37 | 66.90 | 0.88 | 1.95 | 27,829 / 27,888 | 1.47 |
| 96 / 72 | Q4 + DFlash2 | 51.66 | Agent | Fail at receipt | 53.90 | 53.28 | 0.61 | 1.06 | 27,736 | — |
| 96 / 72 | Q4 + DFlash2 | 51.66 | Code | Pass | 56.87 | 55.52 | 0.85 | 1.83 | 27,829 / 27,888 | 1.77 |
| 32 / 24 | IQ2_XXS | 12.38 | Agent | Pass | 54.20 | 53.59 | 1.04 | 1.19 | 27,735 / 27,788 | 1.16 |
| 32 / 24 | IQ2_XXS | 12.38 | Code | Fail at action | 56.54 | 55.15 | — | 1.38 | — | — |
| 16 / 12 | IQ1_S | 10.41 | Agent | Pass | 48.03 | 47.43 | 0.99 | 1.14 | 27,735 / 27,788 | 1.31 |
| 16 / 12 | IQ1_S | 10.41 | Code | Pass | 49.76 | 48.49 | 1.13 | 1.95 | 27,828 / 27,887 | 2.06 |

Failed rows show only completed calls. A dash means no qualifying rate or
no observation. Output rates include prefill and use short, strictly graded
answers. They are sensitive to answer length and cannot be compared to
a decode-only rate or extrapolated to sustained agent sessions.

**Original decision.** Six of ten tasks passed. Only the exploratory IQ1_S arm
completed both tasks. This ledger fails the full gate. The five arms ran in fixed
order with one example per workload. This result does not establish an
accuracy advantage for IQ1_S or a speed effect from DFlash2.

- Both 48 GiB Q4 arms found the ticket and returned the exact JSON. Both
  refused the final request to repeat the receipt. The 72 GiB Q4 arm
  issued another tool call at the JSON step.
- IQ2_XXS found the file and the right comparison. It included four leading
  spaces on both lines despite the tool contract requiring no indentation.
  The grader rejected the edit before applying it.
- On the 12 GiB arm, first prefill took 47.43 s for Agent and 48.49 s for
  Code. Both follow-ups together took about one second per task. The
  next performance study should separate long-prompt processing from
  prefix reuse, and retain the exact action and follow-up grades.

Before changing defaults, vary the ticket and receipt under matched short
and long prompts, then compare a replay from scratch with a cached replay.
This isolates context length and reuse from task-specific behavior.
