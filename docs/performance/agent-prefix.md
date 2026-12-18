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

## Work session check

The full UI probe opens an isolated workspace and three new sessions. Each
asks the local model to read a different file with a new random receipt.
The probe checks the actual assistant answer, the tool name, exactly two
model calls per session and the reader's restored token counts. It discards
the workspace when finished. Use the development dependencies, the bundled
Work harness and a local Chromium installation. Omit `--chromium` for
Playwright's installed Chromium.

```sh
uv run --locked --extra bot python scripts/check_work_anchor.py \
  .build/reader/libexec/llama/llama-server --tier 16 --work-ui \
  --chromium "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
```

On 17 December 2026 the development reader at `d7c2d5f` passed all six
file checks on the reference 96 GiB M2 Max. These are functional checks with
software limits. Neither profile was tested on a physically smaller Mac.

| Weight and engine limit | Fresh session lookup tokens restored | File answer tokens restored | Verified files |
| --- | --- | --- | ---: |
| IQ1_S, 12 GiB | 0 / 2,053 / 2,053 | 2,335 / 2,336 / 2,336 | 3/3 |
| IQ2_XXS, 24 GiB | 0 / 2,053 / 2,053 | 2,335 / 2,336 / 2,336 | 3/3 |

The numbers differ from the gateway-only check because Work supplies its
own tools and instructions. The first lookup in each fresh process starts
cold. The two later sessions reuse instructions while asking for different
files. The UI probe uses the stock profile with read-ahead off.

## Cold prompt experiments

The [batch crossover](experiments/mac16-cold-prefill/review.json) kept the
IQ1_S prompt batch at 512. With 600 synthetic notes, the two first tool
selections totaled 42.97 seconds at 512 and 44.05 at 1,024. Both second
lookups restored 12,505 tokens in each arm. The larger batch won in only
one of the two orders.

The [read-ahead study](experiments/mac16-ple-lookahead/review.json) uses
`EVONINFER_PLE_LOOKAHEAD=1` on the patched local reader. Leave it unset
for the default. The server computes weight row hints from at most the next
known prompt microbatch. It skips media and generated tokens. The queue
holds at most 16,384 row IDs and reserves at most one eighth of the existing
row budget for row data and destination pointers. This reduces the space
available for cached rows. Scratch, allocator overhead and the model itself
are still subject to the process guard.

The foreground stage derives its own row IDs from live KV state. It never
waits for a hint to become correct. It can load an outstanding row again.
A read-ahead failure is retried on demand. A changed shard invalidates the
store. The experiment counts synchronous reads separately from completed
background reads. The latter counter is sampled at the last submission, so
it can miss completions. Neither count measures physical SSD transactions.

Across both complete orders, synchronous row reads fell from 83,562 to
9,648 and staging time from 122.75 to 38.82 ms. At least 74,474 rows were
read in the background. The two cold tool selections took 46.04 seconds
with read-ahead versus 43.39 without it. Both were slower. The controls
and candidates produced the same normalized outputs. These stage counters
include other requests too, so they overstate how much cold latency can be
removed by improving staging alone. Keep the current default off.

## Next decisions

1. Profile the cold prompt on a physical 16 GB Mac. Capture Metal time,
   major faults, swap deltas and pressure along with the first tool call.
2. Compare fixed and adaptive cache reservations with the same trace.
   Look for repeat misses and evictions under pressure before growing the
   store. Reject improved hit rates if the user waits longer.
3. Check alternating tool catalogs and file reads across fresh sessions.
   Keep credentials and distinct system instructions isolated.
