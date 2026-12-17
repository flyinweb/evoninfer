# Mapped Qwen4 experts on Apple silicon

**Decision on 2026-12-17.** Keep direct Metal as the default. The optional
advisor preserved the tested answers and reduced redundant page checks. It
did not reduce elapsed time across the two execution orders. These are
source studies, with no change to the signed client or public performance
records.

## P0 — route and read in place

- Keep the Qwen4 router and top-k selection on Metal. The existing indexed
  matrix kernel addresses an expert at the mapped tensor base plus its ID
  times the expert stride. The reader validates the down and gate/up ranges
  against the original mappings in all 40 layers. It never builds a second
  bank of expert weights. Missing or incompatible mappings disable advice.
- A one-token graph optionally gathers a signed ID per route from a small
  Metal table. Positive means the profile admitted the expert. Both signs
  take the same weight path. There is no CPU lookup between layers. After
  the existing logits synchronization, the host reads the tags to update
  the profile. Table updates, extra graph operations and tag reads have a
  cost even with fully resident weights.
- Preserve batched prefill. Only a scoped, single-slot, target-only decode
  updates heat or schedules page hints. A single-token prompt may still run
  the extra graph operation with an empty table. Advice never changes expert
  selection, quantization, KV state or the acceptance of an answer.

See the [reader hooks](../../native/evon-ple/expert-residency.patch),
[Metal table and advisor](../../native/evon-ple/evon_experts.cpp) and
[previous copy-bank results](qwen-code-locality.md).

## P1 — learn across turns and back off

The [GGUF adapter](../../src/evoninfer/engine/gguf.py) hashes the application,
user, workspace key, repository, language and task into a profile ID. Supply
a stable nonblank `prompt_cache_key` across related sessions. Optional
`metadata` fields are `repository`, `language` and `task`. Without labels, a
bounded sample of the first messages informs the language and the presence
of tools informs the task. Without a workspace key there is no learning.
Only the digest and routing statistics are needed for the profile. This
does not change the existing prompt reuse policy.

Each worker retains at most eight profiles in memory, expires inactive
profiles on access after 15 minutes and forgets them on shutdown. A route
adds 16 points. Admission requires 24 points. Rank per layer every eight
decode steps and on a task change, with score decay every 32 steps.
Profiles share the OS file cache. Separate profile keys do not isolate the
physical pages of the shared weights.

One background thread considers a rotating group of four layers, starting
at layer eight, using previous tokens to predict useful rows. The queue
holds one pending window in addition to the running window. Each window
covers at most 4 MiB. The worker checks mapped ranges with `mincore` and
requests `MADV_WILLNEED` only for ranges with a nonresident page. After 64
consecutive resident ranges, sample every seventh step and recheck at task
boundaries. A cold range or failed check resets the streak. The worker
joins the advisor before releasing the mappings.

The [policy](../../native/evon-ple/expert_policy.h) leaves at least 512 MiB
of headroom when sizing the advisory window from reader RSS. At 90% logical
coverage it reduces the window by one eighth. Unknown or elevated memory
pressure or insufficient headroom stops new advice. The process guard
remains independent. macOS decides when to fetch or reclaim pages.

## Source configuration and inspection

Build the [patched reader](../../scripts/build_paged_reader.py) with the
`evon-experts-v1` marker beside the binary. Select the mapped Metal GGUF
reader with Splash rows enabled, no draft and no recurrent feedback.
Set `EVONINFER_GGUF_EXPERT_MIB=512` in the local engine environment before
startup. Allowed MiB values are 64, 128, 256, 512, 1024 and 2048. This caps
logical coverage, with no reservation or page locking. Remove the variable
or set it to zero and restart to disable. Clients cannot set this budget.

The study driver's `PrefillTrial.trace_rows` sets `EVONINFER_PLE_TRACE=1`
inside the private worker. The normal launcher strips inherited tracing.
Inspect the study ledger's `experts` object or the reader's `evon-experts` lines. In this test each profiled step produced 40 × 8 lookups. Compare
`hot` to `lookups` for logical coverage. Compare `resident`, `advised` and
`errors` for page checks. `overlap` counts checks during the host decode
interval. Neither it nor a successful hint establishes GPU and SSD overlap.
The [Darwin probe](../../tests/expert_pages_probe.cpp) covers first advice
on an untouched sparse temporary mapping and a subsequent resident check.
It cannot measure physical model reads.

## Matched source measurements

On the 38-core GPU M2 Max with 96 GiB, each arm started a fresh reader with
a 12 GiB software guard, IQ1_S, 64 MiB Splash, one slot, 16,384 context,
512-token prefill batches and greedy decoding. The second seed reversed the
order of the two arms. The filesystem cache was uncontrolled. The table
sums both orders, excluding the greeting and the caller-isolation replay.
Ticket time includes the primer and the follow-on ticket.

| Workload | Correct per arm | Direct | Adaptive | Time change | Logical hot | Resident checks, fixed → adaptive | Worst sampled charge, direct → adaptive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Python getters](experiments/qwen-mapped-adaptive-code/attempts/20261217T103703Z-a35245dd/cases.json) | 8/8 | 7.974 s | 8.371 s | +4.99% | 22,124/49,920 | 1,632 → 432 | 9.975 → 9.977 GiB |
| [CI tool tickets](experiments/qwen-mapped-adaptive-tools/attempts/20261217T103738Z-bd08dd75/cases.json) | 4/4 | 12.961 s | 14.039 s | +8.32% | 31,244/81,920 | 2,640 → 636 | 9.977 → 9.993 GiB |

The reader attributed most of the pooled difference to prefill. On code,
prefill rose from 5.107 to 5.455 s and decode from 2.846 to 2.895 s.
On tools, prefill rose from 8.380 to 9.357 s and decode from 4.534 to
4.630 s. The second order was slightly faster end to end for both workloads.
The two orders cannot separate startup and cache variance from the cost
of the extra graph operations.

All corresponding answer fingerprints matched. Later edits reused 1,479
prefix tokens and follow-on tickets reused 2,213. The other caller reused
zero. Both arms had the existing prefix optimization. Every sampled range
was resident, so the model runs issued zero hints. The smaller probe counts
compare separate fixed and adaptive studies. The timing columns use only
the contemporary adaptive study controls.

- Fixed windows: [code and failed admission](experiments/qwen-mapped-code/review.json)
  and [tools](experiments/qwen-mapped-tools/review.json).
- Adaptive windows: [code](experiments/qwen-mapped-adaptive-code/review.json)
  and [tools](experiments/qwen-mapped-adaptive-tools/review.json).

Run `uv run --locked pytest -q tests/test_expert_residency.py` for policy
and mapping checks. To repeat a crossover, provision the pinned reader
and model listed in each plan, freeze a new journal plan with the machine
identity and inputs, then use `scripts/perf_journal.py run` with that study ID.
Preserve all attempts. Require identical correct answers, at least 5%
faster jobs in both orders, peak growth within 128 MiB, 512 MiB of guard
headroom and a repeat on a physical 16 GB Mac before default promotion.
The next experiment should isolate tag collection cost and measure actual
model page faults and I/O stalls on a cold project. A 12 GiB guard on a
96 GiB host cannot reproduce those conditions.

## Follow-up — isolate router cost and first-use residency

Three alternatives retained the IDs selected by the Metal router. The
first two exposed the underlying sort buffer or held a view. Both passed
the Python grading check but changed the observed route fingerprint. They
were rejected. Marking an intermediate output can constrain fusion, but
the second failure means that observation alone does not explain the
difference. The third version copies eight selected integers per layer
instead of uploading a signed table and gathering from it. Both advisors
read their results after the existing logits synchronization.

The final trial checked the ordered route fingerprint, number of routes
and logical admissions against the table on both seeds. It also compared
all request and response hashes and cached token counts against direct
Metal. The direct control has no routing instrumentation. The original
tool replay used a different server-generated call ID in each history.
The retry validated the actual call, then gave the synthetic assistant
call and matching tool response one deterministic ID. This keeps the
full request equality check intact. It does not change the server API.

| Workload | Direct, total / decode | Table, total / decode | Eight-ID copy, total / decode |
| --- | ---: | ---: | ---: |
| [8 Python edits](experiments/qwen-router-reuse-code/review.json) | 7.810 / 2.760 s | 7.957 / 2.802 s | 8.332 / 2.837 s |
| [4 CI tickets](experiments/qwen-router-reuse-tools/review.json) | 12.219 / 4.201 s | 12.968 / 4.342 s | 13.345 / 4.457 s |

All grades and parity checks passed on the final attempts. Copying fewer
bytes did not consistently shorten decode. The copy remains a study arm.

### Cold file mappings

Checksum verification reads the full model before a normal study. To
separate this from first use, the [fresh mapping helper](../../scripts/fresh_maps.py)
checks the verified source identity, creates private APFS clones for each
worker, and measures file page residency with Darwin `mincore`. The driver
rejects a clone with any resident page at startup. It samples again after
the greeting and first lookup, outside the measured calls, and at shutdown.
It removes the clones even on exceptions. No shared caches are purged.

In the [fresh mapping crossover](experiments/qwen-fresh-maps-tools/review.json)
each of four workers began with **0 of 1,298,361 file pages resident**.
After a greeting requesting only the digits 42, each had 9.0824 GiB
resident. That total was unchanged after the first lookup and at shutdown.
The 636 later expert range checks all found resident pages. The two orders
took 11.279 s for direct Metal and 11.521 s with the advisor across the four
tickets. Launch through the greeting added 7.599 s and 7.721 s respectively.

This narrows the hypothesis. Removing checksum warming alone did not create
useful decode-time prefetch opportunities. File-wide totals do not establish
which pages were present, whether individual pages changed, or how many
bytes came from physical storage. The loader requests read-ahead on non-lazy
ranges, and Metal maps the weights. These measurements do not attribute
residency to either mechanism independently.
