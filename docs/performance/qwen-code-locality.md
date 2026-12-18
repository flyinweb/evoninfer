# Qwen4 code locality and recurrent feedback

See [Mapped Qwen4 experts on Apple silicon](mapped-expert-residency.md) for the zero-copy reader, scoped heat profiles and adaptive page checks.

These are source experiments on a 38-core GPU M2 Max with 96 GiB of unified
memory. The Qwen4-35B-A3B IQ1_S reader uses Metal, one slot, a 16,384-token
context, greedy decoding, and 64 MiB for Splash PLE rows. The 12 GiB process
guard reserves a nominal 4 GiB on a 16 GiB Mac. It cannot simulate that Mac's
page faults, memory pressure, bandwidth or swap. No signed installer was timed.

## Do repeated Python edits fit in a small expert bank?

The driver supplies the same 80-function Python module and asks for four new
getters in each of two orders. A fresh worker first answers a greeting. Grading
compares Python syntax trees without executing generated text. Each timed arm
excludes the greeting and expert tracing. The six later edits in each completed
arm reused 1,479 prompt tokens apiece. Every completed comparison produced the
same eight correct answers, each with 20 completion tokens.

| Engine guard | Expert placement | First four edits | Next four edits | Worst sampled charge |
| --- | --- | ---: | ---: | ---: |
| 12 GiB | Direct Metal | 3.714 s | 3.838 s | 9.975 GiB |
| 12 GiB | Host weights and 512 MiB bank | 11.509 s | 11.536 s | 10.694 GiB |
| 12 GiB | Host weights and 2 GiB bank | Unloaded | Unloaded | Crossed guard |
| 16 GiB diagnostic | Direct Metal | 3.755 s | 3.781 s | 9.974 GiB |
| 16 GiB diagnostic | Host weights and 2 GiB bank | 15.070 s | 15.268 s | 12.155 GiB |

See the [512 MiB crossover](experiments/mac16-code-bank/review.json),
[guard trips](experiments/mac16-code-wide-bank/review.json) and
[higher-budget diagnostic](experiments/mac-code-wide-diagnostic/review.json).
The last comparison allocates the engine alone 16 GiB. Keep it out of the
16 GB system profile.

The reader's own timing fields localize the slowdown. Under the 16 GiB
diagnostic guard, the eight edits spent 4.803 s in prefill and 2.712 s in
decode with direct Metal, versus 23.875 s and 6.442 s with the wider bank.
Prefill accounts for about 84% of the added wall time. Even with the 512 MiB
bank under the smaller guard, the same split was 14.159 s and 8.865 s versus
4.809 s and 2.722 s in the control.

A separate [route audit](experiments/mac16-code-locality/review.json) counted
40,608 selections in each order, including greetings and eligible small batches.
The two traces touched 4,442 and 4,444 distinct layer/expert pairs across 40
layers. The same expert number in two layers refers to different weights.
Within each allocation group, sort by frequency using the whole trace. Pinning
the best 738 slots at 512 MiB would cover 58.2–58.9% of selections. The best
2,968 slots at 2 GiB would cover 95.2–95.4%. These are hindsight estimates
for a fixed set. An online replacement policy can behave differently.

The [native counter study](experiments/mac-code-expert-counters/review.json)
measured actual dynamic hits separately from timing. For microbatches of up
to eight tokens, the pooled rate rose from 29,274/57,094 (51.27%) at 512 MiB
to 52,255/57,094 (91.52%) at 2 GiB. Across both recorded size buckets the
reader reported 23.245 and 6.379 GiB of logical uploads, respectively. The
counters include startup and greetings. They deduplicate experts within each
layer lookup, unlike the frequency analysis above.

The [pinned reader's lookup](https://github.com/ggml-org/llama.cpp/blob/60caf033b86575d49e4f8455c4f793d60fab9217/src/llama-moe-cache.cpp#L1519-L1599)
reads routed IDs back, synchronizes the backend, plans slots on the host,
uploads misses, then updates the device slot map. Hits still incur coordination.
Batches larger than 32 tokens bypass this lookup. The placement change also
affects prefill. These measurements do not isolate each cost. Simulated uploads
are neither physical SSD reads nor measured bus traffic.

Keep direct Metal and the separate PLE and prompt caches. The next test should
use repository edits with tests, actual low-memory hardware and a design that
can access resident weights directly without another copy or a per-layer
host synchronization. Never exclude a cold expert from the router to improve
a cache statistic.

## Optional Recirculation in the source build

[Mozer et al., section 2, equations 1 and 2](https://arxiv.org/html/2608.17981v3#S2)
describe changing what later positions can read. The first pass at position
`t` supplies the logits. The replay updates state at that same position. For
this Qwen adaptation, the zero-based destination and source are 12 and 22.
The source is scaled by the ratio of L2 norms of the complete wide residuals.
The replay adds 0.07 times the scaled source to the destination. These settings
are research choices for this model.

The reader saves hybrid partial state, rewinds the provisional attention tail,
replays the token and restores the first-pass logits. It computes prompt tokens
serially too. It has no paired execution or trained adaptive controller.
The [initial study](experiments/qwen-recirculation/review.json) preserves a
failed startup and the corrected single-token compute configuration. The two
integer grades agree across a single pass, zero correction and nonzero
feedback. A changed provisional logit vector shows that the graph consumed the
correction. It does not establish better answers.

The [tool trial](experiments/qwen-recirculation-tools/review.json) ran two
synthetic tickets per arm. All issued the correct function and arguments,
returned the expected receipt and recalled it on a follow-up. Across 791
replayed positions including the greetings, zero of 128 output vectors changed
in the sham and all 128 changed in the nonzero replay before restoration.
The initial prompts and normalized answers matched across arms. Subsequent
raw request hashes differ because the tool exchanges carry run-specific
identifiers. The single-pass jobs took 6.11 and 6.71 seconds, compared with 14.36 and 14.47
seconds for serial feedback. Even the control used a one-token compute
microbatch. Normal parallel prefill was outside this test.

The Python worker removes the private feedback variable from inherited
environments. Select **Recirculation · experimental** under **Inference kernel**
with IQ1_S and Splash Metal, or pass `--gguf-recirculation` with that snapshot.
Choose **Automatic** to revert. A missing marker, CPU reader, prompt batch
override or draft is rejected. Only the study driver can request a sham run.
Keep test inputs synthetic. Configure the local b13104 study build and the
two verified shards as specified by the plans, then reproduce with

```sh
.venv/bin/python scripts/perf_journal.py run mac16-code-bank
.venv/bin/python scripts/perf_journal.py run mac16-code-locality
.venv/bin/python scripts/perf_journal.py run qwen-recirculation
.venv/bin/python scripts/perf_journal.py run qwen-recirculation-tools
```

Run one study at a time. Review each new receipt and ledger before running
`make perf-journal-lint`. Keep the normal product reader on its measured
parallel prefill path.
