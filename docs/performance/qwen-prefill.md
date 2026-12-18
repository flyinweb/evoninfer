# Qwen4 agent prefill and restart

Engineering results, 17 December 2026. The host was a 38-core GPU M2 Max
with **96 GiB** of unified memory. The worker had a 12 GiB guard. A process
limit cannot reproduce the memory bandwidth, file cache, swap or SSD of a
16 GB Mac. These results concern a development build with Qwen4-35B-A3B
UD-IQ1_S, one slot, a 16,384-token context, greedily decoded tools, no
draft, Metal batches of 512 and 64 MiB of Splash PLE rows. They do not
qualify a signed installer, a precision change or a physical 16 GB Mac.

The two cold-map compact trials delivered **30.09 completion tokens/s**
pooled, compared with **24.91** on the matched control. This includes the
first request, a restart after six tickets, and all work on the following
six tickets in each cohort. The result cleared the development threshold
by just 0.3%. Physical 16 GB acceptance remains open.

## What changed

1. **Prompt execution.** The private Qwen4 Metal path combines the
   magnitude, sign and sigmoid operations of the PLE gate in FP32 for
   contiguous multi-token input. Both runs reached the Metal dispatcher,
   but the isolated fusion slowed the workload. Leave the gate disabled.
   A second change keeps the final four prompt tokens in the same batch
   on eligible scoped turns. The original user-boundary split and two
   in-memory checkpoints remain. Short tool continuations then need fewer
   GPU submissions.
2. **Precomputation.** A first real request can populate the cache. A
   local operator can also prime a known system message and tool catalog
   using the helper below. The generated tool calls, if any, are discarded.
   Use an ordinary first request when sessions are short. A synthetic
   request adds cost and has no guarantee of a future hit.
3. **Restart.** The reader saves the full sequence state and token IDs
   immediately before evaluating the first user batch. The state includes
   both attention and recurrent data. On a cold slot the worker restores
   the authenticated state and still checks token IDs. A completed request
   on a live slot continues to use the existing RAM path. This is prefix
   reuse. The agent must still request each tool and read each new receipt.

## Measurement protocol

Each seed runs 12 distinct CI tickets, with a worker shutdown and relaunch
between tickets six and seven. Each ticket requires an exact tool and
argument, a JSON receipt and a follow-up recalling that receipt. The local
fixture returns a different deterministic receipt for each ticket.
The two sequences use Q-104 through Q-115 and Q-209 through Q-220 in
opposite arm orders. All arms receive the same 80 static notes. The grader
normalizes random tool call IDs and checks paired prompt and answer hashes
and streamed text. A final replay with another caller must hit zero tokens.

Divide **all 1,502 completion tokens**, including tool output arguments,
by the sum of the two uninterrupted cohort durations. The clock covers
72 model calls, tokenization, prompt processing, decoding, fixture handling,
grading, initial worker launch, checkpoint writing, shutdown and relaunch.
It excludes setup, model verification and the separate isolation replay.
These are local backend calls, without an external CI service, network
latency or the desktop UI. Native prompt time is a component of elapsed
time. It must not be added twice.

| Matched source study | Control tok/s | Candidate tok/s | Scope |
| --- | ---: | ---: | --- |
| [Persistence alone](experiments/qwen-prefill-sustained/review.json) | 26.78 | 29.83 | No synthetic prime. Seed 209 missed 30. |
| [Persistence and joined tail](experiments/qwen-prefill-tail/review.json) | 26.79 | 31.18 | Initial observation, uncontrolled OS file cache. Persistence alone reached 30.52 in this run. |
| [Clean repeat](experiments/qwen-prefill-tail/attempts/20261217T120356Z-4505649b/cases.json) | 27.44 | 31.16 | Both joined cohorts passed 30 tok/s, at 31.32 and 30.99. Persistence alone reached 30.58. |
| [Cold maps with diagnostic scans](experiments/qwen-prefill-fresh/review.json) | 23.77 | 26.98 | Two full residency scans per timed cohort. |
| [Cold maps with boundary scans](experiments/qwen-prefill-boundary/review.json) | 25.17 | 28.84 | Zero resident pages at launch. Both scans outside timed calls. |

The [launch advice study](experiments/qwen-prefill-advice/review.json)
requested the first 3 GiB of the 9.08 GiB transformer shard in 128 MiB
ranges during launch. It left the 10.73 GiB sparse table alone. Initial
lookups fell from 7.06 and 6.97 seconds to 6.06 and 6.03 seconds. Throughput
rose from 29.09 to 29.78 tok/s. Both cohorts missed 30. An accepted
advisory call does not prove how much data macOS fetched.

The first tail observation recorded an untracked precomputation helper.
The journal excludes it from public record eligibility. The helper was
subsequently committed. Do not pool results across different protocols.

The boundary-only cold run cut native prompt time from 24.57346 to
17.01601 seconds across the 72 calls. It still needed 6.98 and 7.10
seconds for the first lookup, versus 1.63 and 1.52 seconds after restart.
Each restart recovered 2,213 prefix tokens from 122,927,652 bytes. Sampled
worker charge peaked at 9.98 GiB. APFS clones started with zero resident
file pages. No system cache purge was used. This controls the initial
mapping, not controller cache or sustained pressure on a smaller machine.

### Why a precomputed result looks faster

The separate [two-ticket study](experiments/qwen-prefill-p0/review.json)
used two seeds with only two tickets each. The 246 graded tokens took
11.99297 seconds on the control and 12.75668 seconds with the fused gate.
Using the gate plus a prepared state reduced the graded calls to 6.21298
seconds (39.60 tok/s). Priming consumed 8.47305 seconds and greetings
after restart consumed another 2.00642 seconds. Including these calls
gives **14.74 tok/s**, excluding teardown. No sustained study uses that
synthetic prime, gate or greeting.

### Compact cold start

The compact path advises only the first launch, checks system pressure
before each 128 MiB range and shortens the readiness polling interval from
100 to 20 ms. A verified first user checkpoint also allows the worker to
keep up to eight tokens with a short subsequent user message, when at most
64 tokens remain. An existing recurrent anchor at the exact live position
can survive without a redundant copy. The first user boundary and token
comparison are unchanged. These changes were measured together, so the
difference cannot be assigned to any one of them.

The [first cold crossover](experiments/qwen-prefill-compact/attempts/20261217T120713Z-de99fcee/cases.json)
ran three arms under identical zero-residency admission. The ordinary
reader took 60.81909 seconds, persistence plus joined tails took 52.23353,
and compact took 49.94908 (30.07 tok/s). The ordinary first lookup was
8.18 seconds on the first seed and 6.91 on the second. The compact first
lookups were 6.06 and 6.00 seconds. Each compact cohort logged 12 joined
continuations and 10 avoided anchor copies. The two compact rates were
30.09 and 30.05 tok/s. The worker peak was 9.98 GiB. Those small margins
motivated a predeclared independent repeat.

The [independent repeat](experiments/qwen-prefill-compact/attempts/20261217T121110Z-ced84d82/cases.json)
recreated every worker, checkpoint store and model clone. All arms passed
all 24 tickets in each attempt. Every compact restart reused 2,213 tokens.
Every other-key replay was cold.

| Cold crossover | Ordinary tok/s | Joined tok/s | Compact tok/s | Compact seed rates | Native prompt seconds, ordinary to compact |
| --- | ---: | ---: | ---: | --- | --- |
| First | 24.70 | 28.76 | 30.07 | 30.09 / 30.05 | 24.63 to 16.74 |
| Repeat | 25.13 | 28.67 | 30.12 | 30.17 / 30.06 | 24.64 to 16.65 |

Across 48 compact tickets the worker generated 3,004 tokens in 99.82170
seconds. The control took 120.58483 seconds. Throughput rose 20.8% and
aggregate native prefill time fell 32.2%. Model-file checks, short-turn
counters, call hashes and per-case timings are preserved in the
[reviewed journal](experiments/qwen-prefill-compact/review.json).
The narrow margin leaves little room for contention, longer tool schemas
or slower storage. The study itself did not change product defaults or public figures.

## Automatic selection in the source build

On a physical 16 GiB Mac, use **Server → Model setup → Prepare and start**
and keep **Automatic**. The current IQ1_S Metal reader enables compact
prefill, joined tails and private prefix snapshots when the disk allowance
is positive. See the [profile rules and startup checks](../mac-startup.md).
After preparing the pinned files, the equivalent source launch is

```sh
uv run python scripts/build_paged_reader.py
make fusion
uv run evoninfer serve
```

On a larger Mac, select the installed IQ1_S snapshot explicitly to try
the same strategy. The worker limit does not change the detected RAM.

```sh
uv run evoninfer serve --gguf "$MODEL_DIR" --gguf-prefill compact \
  --slots 1 --context 16384 --max-tokens 4096 --total-mib 12288 --disk-mib 512
```

Use `--gguf-prefill standard` to disable the prefill bundle. Set the disk
limit to zero to keep compact compute without new disk snapshots. Existing
files remain on disk until evicted or removed.
The local owner can inspect `agent_prefix` in `/nano/diagnostics` for the
enabled state, reads, writes, byte counts and failures. No bearer token,
workspace path, prompt or cache handle is included in these counters.

For an OpenAI-compatible caller, keep the same credential, user,
`prompt_cache_key`, system message, ordered tools and template options.
Provide one system message followed by one user message for initial capture.
The pre-user prefix must reach a checkpoint boundary of at least 512 tokens.
For optional provisioning, copy only the static fields to a private JSON
file, omitting the user message, model and generation limits. Run
`uv run python scripts/prime_agent_prefix.py agent-template.json` against
the local owner endpoint. Use the same owner for subsequent calls. The
helper refuses transcripts, disables proxies and redirects and prints only
aggregate counters. Run on an idle endpoint because counters are shared.
A RAM hit alone does not establish disk persistence. Verify a write and
a read after a worker restart.

Work uses a stable local routing key only when owner diagnostics advertise
prefix persistence. It binds the launch folder, filesystem identity,
endpoint and credential. Other gateways retain randomized launch scopes.
The owner HTTP provisioning helper restored 2,213 tokens after a worker restart.
The real [Work gateway smoke test](../../scripts/check_work_anchor.py)
restarted both gateway and worker. Q-871 was cold, Q-872 restored 3,775
tokens, and Q-873 in a different folder was cold. All three tool receipts
matched. This check used a longer static prompt than the timing studies.

```sh
uv run --extra bot python scripts/check_work_anchor.py \
  .build/reader/libexec/llama/llama-server --restart-prefix
```

### Storage and privacy

The private state directory contains `gguf-prefix-v1` and `prefix.key`.
Files have owner-only permissions. HMAC-SHA256 binds the opaque namespace
and checkpoint contents. Keys cover the application principal, user,
workspace hint, system message, tool schema, template, context, execution
options and local model and runtime file identities. Changed files invalidate
reuse. The stored system text and tool definitions can be sensitive.
Authentication does **not** encrypt them. Keep storage disabled where
policy forbids persistent model state. With the server stopped, removing
only the checkpoint directory clears this cache.

The store trims on access and startup, with a 24-hour idle lifetime,
eight entries, a 512 MiB per-entry ceiling and the configured disk budget,
whichever limit binds first. Transient serialization in the worker's private
directory can require additional free space. Invalid or inaccessible
checkpoints fall back to ordinary inference. No client can supply a state
path or trigger the private slot endpoint.

## Physical hardware acceptance

The [physical 16 GB plan](experiments/qwen-prefill-physical-16/plan.json)
uses the packaged reader layout under `.build/reader/libexec/llama`.
Build it as above and provision the verified snapshot in the default model
library. On a 16 GB Apple silicon Mac, stop other serving workers and run
`make perf-prefill-16` from the repository root. This dedicated study checks
the host and memory pressure before starting and exits nonzero on failure.
It creates a new journal attempt. Review that attempt following the
[journal](README.md) even if it fails. Use the same model hashes, time
boundaries, seeds and caller-isolation check for an ordinary-map follow-up.
Record memory pressure, swap, sampled charge and the full case files.
To validate one registered crossover, run the following command with its
attempt directory. The physical gate must fail on a 96 GiB host even when
both seeds exceed 30 tok/s.

```sh
uv run python scripts/check_paged_prefill.py "$ATTEMPT" --require-physical-16
```
