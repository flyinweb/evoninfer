# Performance acceptance on Apple silicon

Record the hypothesis and control before timing, then keep every attempt and its engineering decision alongside the case evidence. [Experiment journal and reproduction instructions](performance/README.md)

The benchmark tables below preserve their original run dates, workload and software revisions. The website shows the M2 Max single-client record and the matched four-client runtime comparison. The chart links to the current signed installer’s dated case records. [Mac benchmark results](https://evonwork.vercel.app/#mac-runtimes)

EvonInfer measures the work a caller finishes. The reference agent task has two dependent model calls, an actual tool response and an exact receipt check. Four clients submit eight jobs per process. Both failed and successful jobs consume wall time. The candidate must finish every job correctly, preserve each upstream pass, deliver at least 40% more correct jobs per minute and match or improve P95 ticket latency in each seed group. Single-client generation has a separate 100 output tokens/s requirement across the full conversation.

## Release-source trial on December 11, 2026

On the 38-core, 96 GiB M2 Max, the opt-in throughput profile and cached nanoattention ran the same eight seeds, with eight independent tickets per seed and four clients. All 16 fresh-worker warmups passed. The development rows are the website's four-client chart.

| Cohort | EvonInfer correct jobs/min | Cached nanoattention correct jobs/min | Gain | P95 per ticket, EvonInfer / nanoattention |
| --- | ---: | ---: | ---: | ---: |
| Development | 44.72 (32/32) | 28.97 (26/32) | 54.3% | 7.41 / 9.15 s |
| Held out | 41.85 (32/32) | 25.75 (25/32) | 62.5% | 8.29 / 9.84 s |
| All eight seeds | 43.24 (64/64) | 27.30 (51/64) | 58.4% | See cohort limits above |

The same binaries completed both 16-ticket single-client holdouts, generating 4,130 tokens in 39.94 seconds. The two rates were 110.28 and 95.78 end-to-end tok/s, or 103.42 pooled. The historical recurrent record uses seeds 2609 and 2610 and is tracked independently. [Paired timing review](performance/experiments/m2max-source-profile-integration/review.json)

Broader checks blocked promotion. The profile lost one previously correct tool receipt and one GSM8K answer. Wordy and Bowling lost passing Python assertions. BFCL cases 105 and 164 lost their previously verified outcomes. The throughput profile remains opt-in. [Independent quality review and per-case results](performance/experiments/m2max-release-source-workloads/review.json)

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

For greedy tool requests the profile can propose a function template or bytes already supplied in a JSON observation. The target model verifies each candidate row. Token mismatch hands control back to normal decoding. The model supplies all newly generated argument values. For an exact duplicate tool call after an explicit JSON request, bounded format repair can continue the same live history. A local notice records that the duplicate was declined. A failed replacement cannot dispatch an extra tool. The remaining completion budget and both attempts are charged to the original request.

A checkpoint-only pilot reused 3,237 tokens but lost ticket 6 of seed 1208. Continuation repair recovered that ticket in a separate run. Adding target-verified proposals and the M2 Max bundle brought the two development pilots to 8/8 at 35.84 and 33.82 correct jobs/min. These last runs changed more than one setting. They cannot assign the gain to the Metal archive or the proposal method individually.

## Frozen four-client result

| Cohort | Correct jobs, candidate / upstream | Correct jobs/min, candidate / upstream | P95 ticket, candidate / upstream |
| --- | ---: | ---: | ---: |
| Development | 32/32 · 24/32 | 35.35 · 21.83 | 9.61 s · 11.62 s |
| Held out at freeze | 32/32 · 25/32 | 35.87 · 23.55 | 9.17 s · 11.02 s |
| All eight seeds | 64/64 · 49/64 | 35.61 · 22.67 | See cohort limits above |

The source profile improved correct jobs/min by 57.1% in the fresh comparison and cleared both cohort limits. The development floor also included the faster historical cache-enabled control at 23.23. Time to process all 64 submissions fell from 129.68 s to 107.84 s, a 16.8% reduction. Completing more tickets correctly accounts for the rest of the goodput gain. No ticket or warm-up prefix was copied between measured processes. [All trials and request timing](https://github.com/flyinweb/evoninfer/blob/3c0d66753b62d44d885425cdc19f3d423236e3e3/docs/evidence/performance-gate.json) · [Exploratory profiles, including failed candidates](evidence/agent-throughput-pilots.json)

Native prefill summed to 64.90 s on the candidate and 63.77 s on upstream. Decode summed to 40.34 s and 54.43 s respectively. The candidate recorded 1,660 accepted hint tokens across 176 hint rounds. Its phase clocks cover about 105.25 of the 107.84 wall seconds because this scheduler executes one request on the GPU at a time. At fixed work and correct outputs, halving decode alone would give roughly 1.23× wall-clock throughput. Another 40% would require saving about 30.81 s. Halving prefill would save about 32.45 s under the same fixed-work assumption. These are sensitivity calculations, not measured future gains.

## Broader quality status

The first frozen throughput-profile run passed 4/4 bundled tool tasks and 8/8 GSM8K items. It completed one of two long ledgers, losing a previously passing ledger and gaining the other. Aider passed zero of three whole exercises. Transpose fell from 9 to 8 of 12 assertions and Bowling fell from 25 to 16 of 31. BFCL passed case 82 only. The packaged baseline had passed 164, and upstream had passed 105.

Two single-client 16-ticket conversations requested low reasoning and a 512-token cap per call. Seed 27131 exhausted the cap on ticket 3 after two passes, leaving 13 tickets unattempted. Seed 84137 passed all 16. Across the time actually spent, native decode reached 101.30 tok/s and end-to-end delivery reached 83.14 tok/s. The 100 end-to-end target and full completion requirement both failed. The combined result blocks promotion of the measured source profile. [Initial workload records](evidence/agent-throughput-first-workloads.json)

## Run the checks

Run `make perf-lint` for performance studies. Daily release jobs run `make lint` and qualify the signed artifact with the [usability protocol](../website/README.md#evidence-and-publication). The evidence check runs on Linux and Mac using the measured reference Mac records. A missing seed, changed serving or evaluator files, stale reference, unequal task digest or invalid clock returns a nonzero status. Valid measurements below a limit also return nonzero. A contributor can run the concurrent and extended checks separately with `make perf-agent-lint` and `make perf-workload-lint`.

On the 38-core M2 Max with 96 GiB, build the native engine, install the pinned Q4 and BF16 files and compile the matching Metal bundle. Use a clean checkout at nanoattention commit `6e5db4a76c35a301936b9e19d94f6aa572b13eef` and its published arm64 binary. The public BFCL simulator revision is `6ea57973c7a6097fd7c5915698c54c17c5b1b6c8`. The code workload uses the isolated macOS Python grader. [Build the M2 Max bundle](qwen4-m2max.md) · [BFCL setup](evaluation.md)

```sh
make perf-measure STOCK_CHECKOUT=/path/to/nanoattention STOCK_BINARY=/path/to/stock/nano M2MAX_BUNDLE=.build/qwen4-m2max/embedded
make perf-measure-workloads M2MAX_BUNDLE=.build/qwen4-m2max/embedded BFCL_CHECKOUT=/path/to/gorilla
make perf-lint PERF_EVIDENCE=.build/performance/latest.json QUALITY_EVIDENCE=.build/performance/workloads.json
```

To exercise the measured candidate manually, launch `evoninfer serve --agent-profile throughput --qwen4-m2max-bundle .build/qwen4-m2max/embedded` on the compatible Mac. The release-source CLI exposes this profile as an opt-in. The API reports the selected agent profile in diagnostics. The published Preview 2 installer uses its packaged configuration. The measured specialization requires the matching local artifact.

## How a change earns promotion

1. Write down the bottleneck, predicted phase change and quality risk. Freeze model, weight hashes, reasoning, token cap, hardware, source, grader, case identities and cache policy. Use the fastest measured comparable upstream configuration. Keep the prior shipping engine as a quality floor.
2. Probe one change at a time on development tickets. Look at missed common prefixes, native prefill, accepted speculative rows, total generation time and discarded attempts. Run paired reversals to estimate thermal and order effects. Pool completed work over total time. A per-seed average of ratios overweights short runs.
3. Freeze one profile before the holdout. Start a fresh server and empty application cache for every arm and seed, warm once and alternate arm order. Hash all target and draft files before timing. Four new seeds exercise fresh receipts in the same workflow. They are published regression cases after the first run. Use another preregistered cohort for a future independent confirmation.
4. Exercise different behavior through the ordinary API. Check the bundled math, code and multi-turn ledger cases, the six official BFCL simulator cases and 32 sequential tickets in two continuing conversations. Preserve prior case passes. For partially solved code exercises, retain the published unit-test count. Distinguish a passing entire exercise from the number of its assertions that pass.
5. Commit the case records and run the same lint command in review. Keep a failing candidate opt-in. Record the first lost case and largest phase delta, then change the implicated component and repeat. Apply the 40% threshold to the named reference; it does not compound automatically on every edit. A new incumbent or comparable faster upstream profile prompts a baseline review.

## What an optimality claim would require

For each operation the execution time is at least the greater of the required compute time and the non-overlapped transfer time. For an agent, the bound applies to its dependency chain: prompt preparation, unmatched prefill, verified decoding, tool execution and the next turn. Independent work across clients can overlap. Summing inclusive clocks across parallel workers or dividing the weight file size by advertised bandwidth gives no valid end-to-end ceiling. [Roofline model](https://escholarship.org/uc/item/5tz795vq) · [Speculative decoding and target verification](https://proceedings.mlr.press/v202/leviathan23a.html)

The M2 Max is rated at 400 GB/s. The pinned target has 40 decoder layers and selects eight of 256 routed experts per token. Its three routed MLP projections alone address 540 MiB of packed weights, scales and biases for a target row. Streaming those logical bytes once from DRAM at 400 GB/s would take 1.42 ms. That conditional calculation excludes attention, shared experts, output projection, draft, KV, cache hits and overlap between verified rows. It cannot be used as the model’s minimum token latency or as a prediction of agent throughput. [Apple M2 Max specifications](https://www.apple.com/newsroom/2023/01/apple-unveils-m2-pro-and-m2-max-next-generation-chips-for-next-level-workflows/) · [Audited tensor bytes](evidence/checkpoint-traffic.json)

A separate 512 MiB streaming read/write probe measured 358.60, 374.44 and 385.03 GB/s as the medians of three processes, each with 11 GPU-timed dispatches and 16,398 sampled result words checked. The device exposed a timestamp counter set through this Metal API. No off-chip byte counter for live model execution is present in this record. [Raw GPU intervals](evidence/m2max-stream-bandwidth.json) · [Standalone probe](../scripts/metal_bandwidth.swift)

The next physical measurements are DRAM transactions during a real verify pass, bytes per accepted token, GPU occupancy and dispatch gaps, restore traffic, CPU preparation, and P95 queue time as the number of clients increases. Compare true multi-sequence batching with serialized admission at equal receipts, power and memory pressure. A second laptop, a measured sustained-power run and different agent families are necessary to extend claims beyond this host and workload.
