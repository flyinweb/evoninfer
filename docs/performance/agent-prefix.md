# Reusing long instructions across GGUF agent jobs

A model can finish a tool exchange quickly and still process the entire tool
catalog again on the next ticket. Two things must survive the transition.
The caller must be allowed to reuse the previous state, and the worker must
still have a checkpoint before the first changed token.

## What changed

The local Work gateway assigns an independent, random [cache key](../api.md#repeated-jobs-with-a-shared-prompt).
The GGUF adapter binds it to the authenticated caller, user and leading system
messages. Other clients can opt in. The worker receives only a Boolean hint.
On long prompts it retains an early checkpoint, preferring a user boundary,
and rotates the second checkpoint. The original native comparison still
discards state beyond the exact common token prefix. A tool must return its
own result every time. A failed stream cannot seed the next job.

The [first attempt](experiments/mac16-agent-key/review.json) failed the
post-run source fingerprint check. Its timings are excluded. The next study
used a single frozen reader and a matching namespace for both policies.
The replacement rule was the only treatment.

## Source experiment on 17 December 2026

One 38-core GPU M2 Max with 96 GiB, IQ1_S, a 12 GiB engine cap, a 64 MiB
Splash row cache, 16,384 context tokens and one slot. Each arm started a
fresh process, answered a greeting, ran two three-call tickets, then replayed
the final question with another API key. The table excludes the greeting and
the isolation replay. Each number sums the tool selection, receipt and
follow-up wall times. The two pairs ran in opposite orders.

| Tickets | First job, FIFO / anchor | Second job, FIFO / anchor | Second lookup cached, FIFO / anchor |
| --- | ---: | ---: | ---: |
| Q-104 → Q-105 | 21.95 / 23.23 s | 23.39 / 1.70 s | 0 / 12,505 |
| Q-209 → Q-210 | 22.89 / 22.66 s | 23.04 / 1.68 s | 0 / 12,505 |

All 16 normalized outputs matched across policies, including tool arguments
and both replays. Each second lookup had 12,552 tokens. Both replay requests
under another credential restored zero tokens. The four jobs took 91.28 s
versus 49.27 s including the first jobs. Peak sampled charge was 9.987 GiB
versus 9.983 GiB. Neither arm added a resident slot.

The two initial jobs still dominate time. These synthetic prompts share
almost their entire input. The result does not predict cold sessions,
interleaved clients, output generation speed, physical 16 GB systems or a
signed installation. [Plan](experiments/mac16-agent-anchor/plan.json) ·
[Cases](experiments/mac16-agent-anchor/attempts/20261217T080553Z-8c86e693/cases.json) ·
[Review](experiments/mac16-agent-anchor/review.json) ·
[Regression check](../../tests/test_agent_anchor.py)

## Work transport check

Run the following with the patched reader and preinstalled verified weights.
The test starts a temporary API and a Work gateway. It makes no request to a
remote model or a real CI service. Each synthetic tool observation contains
a fresh random receipt that the local model must reproduce.

```sh
uv run --locked --extra bot python scripts/check_work_anchor.py .build/reader/libexec/llama/llama-server --tier 16
uv run --locked --extra bot python scripts/check_work_anchor.py .build/reader/libexec/llama/llama-server --tier 32
```

On the development reader both IQ1_S and IQ2_XXS restored 0, 3,775 and
3,775 input tokens on three consecutive lookups. Reopening the gateway
returned the count to zero on the same last ticket. All eight receipts
matched. This checks the HTTP gateway and reader, excluding the desktop UI
and the full Harness prompt. IQ2 throughput remains unmeasured here.

## Next decisions

1. Measure real prompt changes between tool calls. Count system edits,
   reordered tools and intervening title requests without recording text.
   Moving volatile metadata must preserve authorization and tool semantics.
2. Measure first-prompt latency separately. Compare prompt microbatches on
   actual small Macs and keep cold and warm times separate.
3. Profile SSD stalls under memory pressure. [Prior row counters](experiments/mac16-splash-rows/review.json)
   recorded about 70 ms total inside staging over both short suites on the
   reference Mac. Prefetch only known future prompt rows, cap in-flight
   bytes and reject a policy that worsens end-to-end time or memory pressure.
4. Compare fixed and adaptive row reservations against the same trace.
   Use eviction, repeat misses, pressure and swap deltas together. Reject
   a higher hit rate if job time, exact grading or system responsiveness worsens.
