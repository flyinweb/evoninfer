# Performance acceptance on Apple silicon

EvonInfer measures the work a caller finishes. The reference agent task has two dependent model calls, an actual tool response and an exact receipt check. Four clients submit eight jobs per process. Both failed and successful jobs consume wall time. The candidate must finish every job correctly, preserve each upstream pass, deliver at least 40% more correct jobs per minute and match or improve P95 ticket latency in each seed group. Each single-client cohort must deliver 100 generated tokens/s end to end, complete every ticket correctly and match or exceed the installed release in correct tickets/min. Completion usage includes reasoning and tool-call tokens.

## What went wrong in the first comparison

The December packaged engine passed all 32 public tickets at 12.00 correct jobs/min. Stock nanoattention 0.3.77 passed 25 at 3.24 with its shipped settings. Enabling the upstream cartridge cache alone raised stock to 23.23 and 26 passes. The original comparison established a gain against a default configuration. Using that ratio as a proxy for the best available engine led engineering toward the wrong bottleneck. [Case records and launch settings](macos-agent-comparison.md)

| Across 32 two-call tickets | Packaged EvonInfer | Stock cache off | Stock cache on |
| --- | ---: | ---: | ---: |
| First-turn native prefill, summed | 107.58 s | 214.86 s | 28.12 s |
| Second-turn native prefill, summed | 5.16 s | 220.12 s | 4.33 s |
| Both turns’ native decode, summed | 33.65 s | 28.00 s | 28.02 s |
| Cached tokens reported on 28 first-turn reuse opportunities | 2,048 each | 0 | 3,236 each |

The 2,048-token checkpoint grid left roughly 1,200 stable tokens to recompute for every later ticket. The memory budget had room. Increasing its size could not create the absent checkpoint. The in-process inferd scheduler retained exact session histories for second turns, but its admission gate still serialized GPU generation. Four connected clients did not imply four-way decode batching. Better structured delivery also cost time. The release could spend its remaining token budget repairing malformed JSON. We now include time and tokens spent in these internal attempts. [Upstream cache implementation](https://github.com/justrach/nanoattention/blob/6e5db4a76c35a301936b9e19d94f6aa572b13eef/tools/qwen4_adapter.py) · [Peer phase totals](evidence/macos-agent-peers.json)

## What the candidate changes

The throughput profile places an additional, tenant-scoped checkpoint at a rendered system and tool boundary. Restoration still requires an exact token match. A native capability bit allows the Python frontend to fall back to regular checkpoints when talking to an older installed worker. The shared Metal process warms once across its resident slots.

For greedy, reasoning-off tool requests with an explicit JSON contract, the current profile can propose a function template or bytes already supplied in a JSON observation. The target model verifies each candidate row. Token mismatch hands control back to normal decoding. The model supplies all newly generated argument values. For an exact duplicate tool call after an explicit JSON request, bounded format repair can continue the same live history. A local notice records that the duplicate was declined. A failed replacement cannot dispatch an extra tool. The remaining completion budget and both attempts are charged to the original request.

A checkpoint-only pilot reused 3,237 tokens but lost ticket 6 of seed 1208. Continuation repair recovered that ticket in a separate run. Adding target-verified proposals and the M2 Max bundle brought the two development pilots to 8/8 at 35.84 and 33.82 correct jobs/min. These last runs changed more than one setting. They cannot assign the gain to the Metal archive or the proposal method individually.

## Frozen four-client result

| Cohort | Correct jobs, candidate / upstream | Correct jobs/min, candidate / upstream | P95 ticket, candidate / upstream |
| --- | ---: | ---: | ---: |
| Development | 32/32 · 24/32 | 35.35 · 21.83 | 9.61 s · 11.62 s |
| Held out at freeze | 32/32 · 25/32 | 35.87 · 23.55 | 9.17 s · 11.02 s |
| All eight seeds | 64/64 · 49/64 | 35.61 · 22.67 | See cohort limits above |

The source profile improved correct jobs/min by 57.1% in the fresh comparison and cleared both cohort limits. The development floor also included the faster historical cache-enabled control at 23.23. Time to process all 64 submissions fell from 129.68 s to 107.84 s, a 16.8% reduction. Completing more tickets correctly accounts for the rest of the goodput gain. No ticket or warm-up prefix was copied between measured processes. [All trials and request timing](evidence/agent-throughput-first-timing.json) · [Exploratory profiles, including failed candidates](evidence/agent-throughput-pilots.json)

Native prefill summed to 64.90 s on the candidate and 63.77 s on upstream. Decode summed to 40.34 s and 54.43 s respectively. The candidate recorded 1,660 accepted hint tokens across 176 hint rounds. Its phase clocks cover about 105.25 of the 107.84 wall seconds because this scheduler executes one request on the GPU at a time. At fixed work and correct outputs, halving decode alone would give roughly 1.23× wall-clock throughput. Another 40% would require saving about 30.81 s. Halving prefill would save about 32.45 s under the same fixed-work assumption. These are sensitivity calculations, not measured future gains.

## Broader quality status

The first frozen throughput-profile run passed 4/4 bundled tool tasks and 8/8 GSM8K items. It completed one of two long ledgers, losing a previously passing ledger and gaining the other. Aider passed zero of three whole exercises. Transpose fell from 9 to 8 of 12 assertions and Bowling fell from 25 to 16 of 31. BFCL passed case 82 only. The packaged baseline had passed 164, and upstream had passed 105.

Two single-client 16-ticket conversations requested low reasoning and a 512-token cap per call. Seed 27131 exhausted the cap on ticket 3 after two passes, leaving 13 tickets unattempted. Seed 84137 passed all 16. Across the time actually spent, native decode reached 101.30 tok/s and end-to-end delivery reached 83.14 tok/s. The 100 end-to-end target and full completion requirement both failed. The combined result blocks promotion of the measured source profile. [Initial workload records](evidence/agent-throughput-first-workloads.json)

A full repeat passed both ledgers and all eight math cases. It again failed all three coding exercises, with 13/31 Bowling assertions versus the archived 25/31. BFCL again lost 105 and 164. This time the first low-reasoning conversation exhausted the 512-token cap on ticket 4 and left 12 unattempted. The second completed all 16. Observed end-to-end speed was 73.27 tok/s with 19/32 correct. The installed control on these same two seeds completed 32/32 at a pooled 83.28 tok/s. A generic-kernel experiment with the fast policy limited to explicit JSON requests completed 32/32 at 84.24 tok/s. These outcomes isolate the regression to the candidate configuration as a whole. Attribution to an individual numerical or scheduling change needs a matched ablation. [Repeated quality grades](evidence/agent-throughput-repeat-workloads.json) · [Same-input investigation](evidence/recurrent-profile-investigation.json) · [Candidate review](https://github.com/flyinweb/evoninfer/pull/1)

Two follow-up configurations reversed seed order. The scoped policy on the embedded Metal archive passed 32/32 at 84.59 tok/s. The original policy on generic kernels also passed 32/32 at 86.48 tok/s. Per-ticket grades are available for each profile. Neither change alone reproduced the early abort in these follow-ups. A repeatable interaction between the archive, verification policy and resulting token history remains under investigation. [Policy and kernel comparison](evidence/recurrent-profile-investigation.json)

To reproduce the scoped follow-up from commit `7272a82`, apply the [recorded experimental diff](../scripts/fixtures/agent-scoped-policy.patch) in a separate checkout. Set `EVONINFER_SEMANTIC_PREFIX=1`, `EVONINFER_CONTINUATION_REPAIR=1`, `EVONINFER_REQUEST_PROPOSALS=1` and `NANO_DFLASH_FIRST_TOOL_EXACT=1` in the server environment. Start the normal server with a 16,384-token context. Add the matching bundle only for the archive arm. Run the recurrent driver with `--jobs 16 --effort low --compact-report --user-hint-width 32` and the two published seeds. Keep a fresh application directory per profile.

A subsequent developer probe added target verification of proposals derived from the previous turn and the current tool observation. Keeping the same low reasoning setting, 512-token budget and compiled bundle, it completed both 16-ticket conversations. The separate observed rates were 115.24 and 108.23 end-to-end tok/s. Pooled across both conversations, the pilot generated 7,095 tokens in 63.10 s, or 112.43 tok/s and 30.43 correct tickets/min. The installed engine generated 4,885 in 58.66 s, or 83.28 tok/s and 32.73 correct tickets/min. The pilot therefore missed the service-rate floor despite its higher token rate. These seeds have been used in development. The next candidate will also run sequential seeds 39017 and 67283, and four-client seeds 61147, 73919, 59281 and 46073, with the original settings. Each new cohort must independently meet its full quality and speed thresholds. [Pilot records](evidence/agent-verified-history-pilot.json)

The full native reference suite on the 38-core M2 Max passed 194/204 with an 8 GiB Metal test limit. All ten failing test groups also appear by name in the earlier stock 0.3.75 run. Some of these groups cover Qwen4 fast-path arithmetic. Matching failures in a control do not establish numerical parity. [Native test identities and environment](evidence/native-tests.json)

## Second frozen profile on twelve paired seeds

The new source profile processed 96/96 correct tickets in 160.16 s. The cache-enabled upstream processed 82/96 in 193.18 s. The pooled rates were 35.96 and 25.47 correct tickets/min, a gain of 41.2% and a 17.1% reduction in total elapsed time. Two of the three cohorts missed the independent 40% floor. The profile therefore failed the concurrent gate. The concurrent checker recomputes all three decisions from individual cases. [Case records and cohort grades](evidence/performance-gate.json)

| Four-client cohort, 32 tickets each | Correct, candidate / stock | Candidate / stock correct tickets per minute | Gain | P95, candidate / stock |
| --- | ---: | ---: | ---: | ---: |
| Development | 32 / 29 | 35.35 / 26.34 | +34.2% | 9.37 / 11.31 s |
| Previous holdout | 32 / 30 | 34.67 / 27.54 | +25.9% | 9.52 / 11.46 s |
| Preregistered confirmation | 32 / 23 | 38.04 / 22.35 | +70.2% | 8.31 / 10.77 s |

A sensitivity check resampled the twelve measured seed pairs with replacement, keeping each candidate time, stock time and both pass counts together. With 50,000 samples of twelve pairs and NumPy PCG64 seed 20261210, the 2.5th and 97.5th percentiles of pooled goodput gain were 28.1% and 60.3%. This describes variation among the measured tickets on this machine. It provides no population estimate for other workflows or Macs.

Replaying the original eight seeds, the stock binary went from 49 to 59 correct responses while its total time changed from 129.68 to 131.42 s. Eleven previously failing stock tickets passed and one previous pass failed. The initial 15 failed responses contained invalid final JSON. The repeat had three invalid documents and two extra tool calls. EvonInfer completed all 64 in both rounds, taking 107.84 and 109.69 s. This measured variation accounts for most of the shift in the reported relative gain. The specific source of changes in the stock token stream still needs a matched token replay.

On the development cohort, the candidate needed 34.31 s of native prefill and 18.90 s of native decode. Four cold prefixes accounted for 21.22 s of prefill. The stock control needed 32.96 s of prefill and 27.37 s of decode. Caching brought the amount of new input close in both arms, with 14,965 tokens for the candidate and 14,993 for stock. These clocks locate the remaining cost in cold prefill and short restored suffixes. They also show how changes in the control’s task success rate affect goodput.

The candidate completed all four sequential 16-ticket conversations. The two disclosed seeds produced 7,618 tokens in 61.51 s, or 123.86 tok/s and 31.22 correct tickets/min. The two new seeds produced 5,267 tokens in 48.60 s, or 108.38 tok/s and 39.51 correct tickets/min. Their separate rates were 98.68 and 117.51 tok/s. The disclosed cohort fell short of the historical installed service rate of 32.73 tickets/min. Across all four conversations the measured rate was 117.03 tok/s, including reasoning and tool syntax.

The same source passed 4/4 bundled tool tasks, 8/8 GSM8K cases and 2/2 ten-turn ledgers. The three coding exercises passed 9/12, 15/25 and 22/31 assertions, compared with installed floors of 9/12, 21/25 and 25/31. In six official BFCL simulations it passed case 82. On case 105 the second user turn requested watchlist updates. The assistant listed stocks and ended the turn without any of the three required additions. On case 164 the first state mismatch occurred at the third user turn following authentication and a booking call. Tool names alone cannot identify a mismatched argument or state field.

## Run the checks

`make lint` invokes `make perf-lint` after Ruff and rustfmt. All GitHub contract jobs run that same command. The evidence check runs on Linux and Mac using the measured reference Mac records. A missing seed, changed serving or evaluator files, stale reference, unequal task digest or invalid clock returns a nonzero status. Valid measurements below a limit also return nonzero. A contributor can run the concurrent and extended checks separately with `make perf-agent-lint` and `make perf-workload-lint`.

On the 38-core M2 Max with 96 GiB, build the native engine, install the pinned Q4 and BF16 files and compile the matching Metal bundle. Use a clean checkout at nanoattention commit `6e5db4a76c35a301936b9e19d94f6aa572b13eef` and its published arm64 binary. The public BFCL simulator revision is `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`. The code workload uses the isolated macOS Python grader. Single-client comparisons run all four conversations again with the installed EvonInfer 0.1.0 launcher and verify its release manifest. The earlier measured installed rate also applies on matching seeds. Use the workload script’s `--installed-engine` option when the launcher lives outside the normal macOS application support directory. [Build the M2 Max bundle](qwen4-m2max.md) · [BFCL setup](evaluation.md)

```sh
make perf-measure STOCK_CHECKOUT=/path/to/nanoattention STOCK_BINARY=/path/to/stock/nano M2MAX_BUNDLE=.build/qwen4-m2max/embedded
make perf-measure-workloads M2MAX_BUNDLE=.build/qwen4-m2max/embedded BFCL_CHECKOUT=/path/to/gorilla
make perf-lint PERF_EVIDENCE=.build/performance/latest.json QUALITY_EVIDENCE=.build/performance/workloads.json
```

To exercise the measured candidate manually, launch `evoninfer serve --agent-profile throughput --qwen4-m2max-bundle .build/qwen4-m2max/embedded` on the compatible Mac. This command applies to the candidate checkout. The installed default remains the separate packaged profile. The measured specialization requires the matching local artifact.

## How a change earns promotion

1. Write down the bottleneck, predicted phase change and quality risk. Freeze model, weight hashes, reasoning, token cap, hardware, source, grader, case identities and cache policy. Use the fastest measured comparable upstream configuration. Keep the prior shipping engine as a quality floor.
2. Probe one change at a time on development tickets. Look at missed common prefixes, native prefill, accepted speculative rows, total generation time and discarded attempts. Run paired reversals to estimate thermal and order effects. Pool completed work over total time. A per-seed average of ratios overweights short runs.
3. Freeze one profile before the holdout. Start a fresh server and empty application cache for every arm and seed, warm once and alternate arm order. Hash all target and draft files before timing. Four new seeds exercise fresh receipts in the same workflow. They are published regression cases after the first run. Use another preregistered cohort for a future independent confirmation.
4. Exercise different behavior through the ordinary API. Check the bundled math, code and multi-turn ledger cases, the six official BFCL simulator cases and 64 sequential tickets in four continuing conversations. Preserve prior case passes. For partially solved code exercises, retain the published unit-test count. Distinguish a passing entire exercise from the number of its assertions that pass.
5. Commit the case records and run the same lint command in review. Keep a failing candidate opt-in. Record the first lost case and largest phase delta, then change the implicated component and repeat. Measure the 40% threshold against the named reference throughout an iteration. A new incumbent or comparable faster upstream profile prompts a baseline review.

## What an optimality claim would require

For each operation the execution time is at least the greater of the required compute time and the non-overlapped transfer time. An agent’s dependency chain includes prompt preparation, unmatched prefill, verified decoding, tool execution and the next turn. Independent work across clients can overlap. Summing inclusive clocks across parallel workers or dividing the weight file size by advertised bandwidth gives no valid end-to-end ceiling. [Roofline model](https://escholarship.org/uc/item/5tz795vq) · [Speculative decoding and target verification](https://proceedings.mlr.press/v202/leviathan23a.html)

The M2 Max is rated at 400 GB/s. The pinned target has 40 decoder layers and selects eight of 256 routed experts per token. Its three routed MLP projections alone address 540 MiB of packed weights, scales and biases for a target row. Streaming those logical bytes once from DRAM at 400 GB/s would take 1.42 ms. That conditional calculation excludes attention, shared experts, output projection, draft, KV, cache hits and overlap between verified rows. It cannot be used as the model’s minimum token latency or as a prediction of agent throughput. [Apple M2 Max specifications](https://www.apple.com/newsroom/2023/01/apple-unveils-m2-pro-and-m2-max-next-generation-chips-for-next-level-workflows/) · [Audited tensor bytes](evidence/checkpoint-traffic.json)

A separate 512 MiB streaming read/write probe measured 358.60, 374.44 and 385.03 GB/s as the medians of three processes, each with 11 GPU-timed dispatches and 16,398 sampled result words checked. The device exposed a timestamp counter set through this Metal API. No off-chip byte counter for live model execution is present in this record. [Raw GPU intervals](evidence/m2max-stream-bandwidth.json) · [Standalone probe](../scripts/metal_bandwidth.swift)

The next physical measurements are DRAM transactions during a real verify pass, bytes per accepted token, GPU occupancy and dispatch gaps, restore traffic, CPU preparation, and P95 queue time as the number of clients increases. Compare true multi-sequence batching with serialized admission at equal receipts, power and memory pressure. A second laptop, a measured sustained-power run and different agent families are necessary to extend claims beyond this host and workload.
