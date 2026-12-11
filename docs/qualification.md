# Local release qualification

The benchmark tables below preserve their original run dates, workload and software revisions. The website shows the M2 Max single-client record and the matched four-client runtime comparison. The chart links to the current signed installer’s dated case records. [Mac benchmark results](https://evonwork.vercel.app/#mac-runtimes)

Release 0.1.0, measured on an Apple M2 Max with 38 GPU cores and 96 GiB unified memory running macOS 26.6.2. The four-client comparison uses clean stock nanoattention v0.3.75 and the integrated v0.3.75 native engine. Detailed records preserve the binary and checkpoint revisions, input hashes, individual grades and timing.

## Preview 3 signed installer

The signed Preview 3 DMG completed 30/32 four-client CI tickets in 169.02 s (10.65 correct jobs/min, P95 25.90 s). One response repeated a tool call after receiving its result. Another returned an incorrect receipt or status. In the separate one-client recurrent workload it completed 32/32 in 68.49 s (28.03 correct jobs/min). Both trials used the same stapled image and locked weights on the 38-core GPU, 96 GiB M2 Max. [Four-client cases](../website/public/benchmarks/v0.1.0-preview.3.json) · [Recurrent cases](../website/public/benchmarks/recurrent/v0.1.0-preview.3.json) · [Clean Mac installation check](https://github.com/flyinweb/evoninfer/actions/runs/48695192613)

## Signed installer repeat on the original two recurrent seeds

The Preview 2 installer ran the same two 16-ticket conversations, under low reasoning effort with a 32-token history hint, on the 96 GiB M2 Max. Each seed used a fresh worker and cache, a separate two-turn JSON warmup and the unchanged runbook. The historical kernel experiment also performed numerical checks before warmup. Temperature and system load were not hardware-locked.

| Recurrent profile | Correct / requested | Wall time | Correct jobs/min | Output tokens |
| --- | ---: | ---: | ---: | ---: |
| December 8 tuned default experiment | 32/32 | 39.69 s | 48.37 | 3,502 |
| December 10 Preview 2 signed installer | 18/32 | 70.86 s | 15.24 | 8,146 |

Preview 2 passed all 16 tickets on seed 2609. On seed 2610 it passed the first two. The remaining 14 failed the tool and receipt checks. The fastest individually timed 16-ticket seed in a fully correct two-seed comparison reached 49.62 jobs/min. The public headline uses the pooled, fully correct two-seed result. The four-client comparison uses independent CI tickets and its own grading contract. [Historical case records](evidence/qwen4-m2max.json) · [Preview 2 case records](https://evonwork.vercel.app/benchmarks/recurrent/v0.1.0-preview.2.json)

During the record run, native decoding averaged 148.53 tok/s. Preview 2 averaged 147.83 tok/s. On seed 2610, output rose from 1,773 to 6,019 tokens. In a diagnostic replay of ticket 3, the model supplied a status and receipt before calling the live tool. The receipt was absent from its input and differed from the tool oracle. The reporting turn then reached its 512-token limit. In a second fresh worker the same default configuration passed all four diagnostic tickets. Disabling history hints or using a one-row verifier each also passed four. Cold fixed-input probes selected the right tool four times. These limited replays identify an intermittent tool-selection failure. They leave the individual contributions of history reuse and adaptive verification unresolved. [Installer replay records](evidence/preview2-recurrent-diagnosis.json)

A native-worker crossover kept the signed Preview 2 frontend, fusion library, model files and evaluator fixed. The original timed worker ran first and last. On the first four tickets of seed 2610 it passed both runs, using 657 and 652 tokens. The shipping worker passed both middle runs, using 810 and 883 tokens. On the full two seeds, the original worker with this frontend passed 32/32 in 72.28 seconds at 26.56 correct jobs/min, using 7,539 tokens (104.30 output tok/s end to end). The historical high therefore varies even when the exact timed executable is restored. The shipping worker's executable code section matches the later qualified binary byte for byte. Its code section differs from the original timed binary. [Worker fingerprints, trial order and every grade](evidence/preview2-recurrent-diagnosis.json)

For the 32 independent four-client tickets, the signed installer and the M2 Max agent profile both passed every case. The first calls contained 104,576 prompt tokens in either run. The installer processed 47,232 new prefill tokens across those requests, consuming a summed 95.47 seconds of native prefill. The benchmark profile processed 13,940 in 29.68 seconds. The profile stores a checkpoint at the shared system and tool boundary. These are sums over first calls. Whole-run wall time was 154.97 and 54.32 seconds, respectively. [Case and phase records](evidence/preview2-recurrent-diagnosis.json) · [Four-client runtime comparison](https://evonwork.vercel.app/#four-client)

## Qwen4 on the 38-core M2 Max

Two specialized Metal builds ran the pinned Qwen4 target and DFlash2 draft through the same API, native binary and tuned EvonInfer settings as the control. The first build fixed expert projection shapes and draft convolution dimensions. The second also compiled ten BF16 coefficient tables copied from the draft. Capturing ordinary agent and long-prefix traffic produced 131 pipeline entry points. Short numerical probes added three, the alternative expert verifier added five, and the quality suites added three. Both final archives strictly reloaded all 142. The GPU also returned the expected bits for all 81,920 embedded coefficients and all 8,192 words in the unknown-offset control. [Build and verification instructions](qwen4-m2max.md)

Each initial arm ran 16 recurrent two-turn tickets per seed (2609 and 2610) and eight separate tickets per seed with four concurrent clients (2621 and 2622). Each fresh worker received a separate untimed warm-up ticket. The order of the three builds reversed on the second seed. The production DFlash2 adaptive verification policy was enabled. Totals below divide total output or total passes by total wall time across both seeds.

| Build | Single passes | Single end-to-end tok/s | Single correct/min | Four-client passes | Four-client correct/min |
| --- | ---: | ---: | ---: | ---: | ---: |
| Default | 32/32 | 88.23 | 48.37 | 16/16 | 12.94 |
| Fixed dimensions, buffered weights | 32/32 | 85.17 | 20.34 | 15/16 | 11.64 |
| Fixed dimensions, embedded draft weights | 32/32 | 95.99 | 42.68 | 16/16 | 15.69 |

The embedded arm gained 21.2% in four-client correct throughput over the same tuned control on this pair. In the single stream it produced 4,318 tokens versus 3,502 for the default on the same 32 tickets. Generating more tokens raised the token-rate comparison while increasing total task time. The buffered arm repeated a tool call after receiving the result on ticket 4 (zero-based) of seed 2621. [Measurements and per-case grades](evidence/qwen4-m2max.json)

Two additional seeds used the expanded archive with strict runtime lookup, the same shader and coefficient digests and matching controls on the rebuilt worker. Mode 0 is the default expert verifier. Within each row, both builds received identical seeded inputs.

| Four-client sample | Default correct/min | Embedded correct/min | Default passes | Embedded passes | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial seeds 2621, 2622, mode 0 | 12.94 | 15.69 | 16/16 | 16/16 | +21.2% |
| Holdout seeds 2801, 2802, mode 0 | 9.14 | 14.88 | 16/16 | 16/16 | +62.8% |
| All four seeds, mode 0 | 10.71 | 15.27 | 32/32 | 32/32 | +42.6% |
| Holdout seeds 2801, 2802, alternative verifier (mode 1) | 11.04 | 13.38 | 15/16 | 16/16 | +21.2% |

The default mode-0 worker recovered from a numerical failure on seed 2801. Including that recovery measures the user's wall time. Dropping seed 2801 from both arms gives a 20.7% improvement on the other three seeds. Both embedded holdout workers used precompiled pipelines throughout the measured requests, with 129 distinct hits in mode 0 and 134 in mode 1. The wider task set, the stable 40% gate and the single-stream 100 tok/s gate remain open. [Per-seed wall time, retries and archive counters](evidence/qwen4-m2max.json)

**Numerical controls.** Each comparison checked 1,986,560 FP32 words and 52 generated token IDs over four real-model requests. With single-row verification the three fresh inputs (1, 129 and 2,053 tokens) matched bit for bit across both specialized builds and the repeated control. On the 13-token continuation, even two unmodified control workers differed by up to 0.3811 in prefill logits and 0.1903 in final logits. With adaptive verification the largest default-to-embedded difference reached 1.6556. Every generated ID matched on these probes. Full-logit equivalence on continuation remains an open issue. [Per-phase differences and reference hashes](evidence/qwen4-m2max.json)

**Why single-client ticket throughput fell.** All 816 extra completion tokens in the original embedded run came from seed 2610. The first ticket added 111 tokens after the tool returned. Each of the next 15 added 27 tokens when calling the tool and 20 when reporting its result. The original traces retained token counts. A separate four-worker replay compared the generated IDs and counted reasoning tokens on the first four tickets of the same seed. The two default runs passed 3/4 and 4/4. Both embedded runs passed 4/4. [Historical request counts and replay grades](evidence/qwen4-agent-trajectory.json)

In the first default/embedded pair, both workers produced the same 59-token tool call and consumed the same 1,402-token prompt after the tool returned. Their first difference was reasoning token 43. The first answer used 148 reasoning tokens on the default build and 112 on the embedded build. Each used another 17 completion tokens and delivered identical text. Both builds also diverged on a repeat of their own first request under adaptive verification. A fresh single-row replay of that first prompt produced the same 61 token IDs on all four workers. [Token positions, prompt digests and fixed-input controls](evidence/qwen4-agent-trajectory.json)

Swapping the first ticket's conversation history changed the next tool call from 67 tokens to 148 on the same embedded worker under single-row verification. The default worker reproduced both outputs token for token with the corresponding histories. A small early change can therefore alter the cost of later tickets even when the user sees the same answer. The original token IDs and live scores at the point of divergence were unavailable. [History replay results](evidence/qwen4-agent-trajectory.json)

**Broader quality checks.** The 139-pipeline strict archive returned HTTP 502 on all eight GSM8K prompts because the short-prompt BF16 matrix path was absent. Capturing the ordinary worker identified three missing entry points. The final 142-entry archive passed 8/8 GSM8K prompts, matching the default. Both arms scored 9/12 unit tests on the Aider transpose exercise and therefore failed the exercise. The final embedded arm passed the selected ten-turn ledger and final audit. The default completed nine of ten intermediate states and passed the audit. The final strict worker reported zero pipeline misses throughout all three suites. [Bundled kernel list](../scripts/fixtures/qwen4-m2max-kernels.txt) · [Original failures and corrected results](evidence/qwen4-m2max.json)

The same final archive passed a separate four-client smoke run (4/4, 135 pipeline hits, zero misses). Python and browser tests passed 94/94 plus seven subtests. Six Rust tests and the Lean binding checks passed. With a 4 GiB test buffer ceiling the generic native kernel suite passed 191/203 on this checkout and 192/203 on a freshly built `80d0ca2` control. Eleven failed groups overlapped. The remaining Wave 14 group also failed once in four isolated control runs with the original failing seed. The candidate passed those four isolated repeats. The full native correctness gate remains open. [Test identities and repeat results](evidence/qwen4-m2max.json)

## Installed service verification

Four matched seeds on the installed service completed 32/32 exact two-turn CI tickets with four clients at 10.643 correct jobs/min. The recorded stock controls completed 25/32 at 3.499 correct jobs/min. All stock passes and all input hashes matched, for a 204.2% increase in this workload. Each seed reset and warmed the native worker. The API process remained live. Stock controls were reused from the earlier paired runs. This comparison measures correct work under concurrency. [Installed results and per-case timing](evidence/production-agents.json)

The final installed package repeated the four-seed run after the launcher bytecode fix. It again passed 32/32, retained every stock pass, and measured 10.259 correct jobs/min against the same recorded stock controls. The two installed runs measured gains of 193.2% and 204.2%. The benchmark held the case input hashes, model revisions, native binary and scoring rule fixed. [Final installed repeat](evidence/production-agents-repeat.json)

## Earlier paired agent comparison

| Seed, eight tickets each | Stock passes | Integrated passes | Stock correct/min | Integrated correct/min |
| --- | --- | --- | --- | --- |
| 1208 | 8/8 | 8/8 | 4.408 | 13.156 |
| 1209 | 6/8 | 8/8 | 3.329 | 13.451 |
| 1217 | 5/8 | 8/8 | 2.798 | 13.174 |
| 1301, fresh paired holdout | 6/8 | 8/8 | 3.446 | 8.675 |
| Pooled | 25/32 | 32/32 | 3.499 | 11.712 |

The observed increase was **234.8%**. All 25 previously passing cases passed again. Each client chose a tool in the first call, received its newly generated receipt and produced the required exact JSON in the second. Each request carried a 160-line reference directory. All stock and candidate input hashes matched. Timed wall time totaled 428.748 seconds for stock and 163.936 seconds for the integration. P95 job latency ranged from 53.0 to 57.3 seconds across stock trials and 19.0 to 35.8 seconds across integrated trials. These are per-trial percentiles over eight cases.

The first three controls were recorded during the preceding same-machine comparisons with the identical stock binary and settings. All four integrated arms and both arms of seed 1301 ran for the final comparison. Seed 1301 alone improved correct/min by 151.8%. The small ticket workload does not establish performance across all agents. [Matched cases and timings](evidence/qualified-agents.json)

A second fresh comparison on seed 2031 completed 4/6 stock versus 6/6 integrated. The six-ticket energy run used a separate sample size. Both arms' CPU and GPU counters and all cases are available. [Energy and throughput](evidence/energy-agents.json)

Earlier trials exposed real regressions. An unsupported rewind failed every two-call job. After repairing rewind, a faster candidate lost a previously passing case despite equal total grades. Removing complete JSON fences alone still lost a baseline pass. All candidates and controls remain available for inspection. [Rewind failure](evidence/rewind-regression.json) · [First delivery comparison](evidence/before-json-delivery.json) · [Fence-only comparison](evidence/fence-only-trial.json)

## Recurrent single-client conversations

One client executes 16 two-call jobs per seed in a continuing conversation with reasoning effort low. Each status and receipt must be unique and exact. Output tokens include the reported reasoning tokens. Native decode excludes prefill. End-to-end time includes each tool call, observation, prefill and final answer. Rates pool tokens over the corresponding total time.

| Policy | Correct jobs | Native decode tok/s | End-to-end tok/s |
| --- | --- | --- | --- |
| Default, three seeds | 48/48 | 106.50 | 81.95 |
| Immediate user-turn history, width 32, same three seeds | 43/48 | 141.73 | 103.41 |
| Immediate user-turn history, width 24, four seeds | 59/64 | 140.12 | 100.72 |
| Immediate user-turn history, width 16, four seeds | 58/64 | 141.74 | 94.43 |
| History at width 32 after three observations, four seeds | 53/64 | 147.88 | 99.52 |
| First tool verification cap four, width 32, six seeds | 91/96 | 139.78 | 84.40 |
| Explicit two-field response, width 32, six seeds | 96/96 | 125.67 | 86.08 |

Seeds 131 and 133 individually passed 16/16 at 107.23 and 100.22 end-to-end tok/s with width 32. Seed 132 lost five jobs. On the width 24 trial, every one of the five failed grades selected the correct tool and arguments and reported the exact receipt. The status check failed. Default and width 32 were tested before the bounded JSON delivery retry with the same native binary. This free-text workload does not request JSON delivery. Width 24 and 16 ran against the installed engine archive. In the delayed trial, captured strict failures included correct status fields followed by an explicit negation of the alternative statuses. The scorer retains these failures. An additional two-line output contract passed 96/96 and completed 36.1 correct tickets/min. It changed the prompt and generated fewer tokens per ticket. [First observation cap trial](evidence/recurrent-first-cap4.json) · [Delayed proposals and failed text](evidence/recurrent-delayed.json) · [Two-field contract](evidence/recurrent-compact.json) · [Default](evidence/recurrent-default.json) · [Width 32](evidence/recurrent-wide.json) · [Width 24](evidence/recurrent-width24.json) · [Width 16](evidence/recurrent-width16.json)

### Longer conversations and short catalogs

Four new seeds each ran 32 successive two-call tickets with the same compact prompt, history proposal policy and frozen runbook. Both builds passed all 128 tickets. The conventional grid took 536.06 s, or 14.33 correct/min, and produced 25,737 output tokens at 48.01 end-to-end tok/s. The experimental 1,024-token first checkpoint took 480.77 s, or 15.97 correct/min, and produced 17,083 tokens at 35.53 end-to-end tok/s. For the last 28 tickets of every conversation, all 112 passed at 48.00 and 33.76 end-to-end tok/s respectively. The shorter grid retained five numerical recovery events against ten in the conventional run. It restored a 1,024-token static prefix once across the four short-grid seeds. Output lengths varied and a single trial per seed does not isolate the source of the job-rate change. [Conventional grid](evidence/long-agent-grid.json) · [Short first checkpoint](evidence/long-agent-short-root.json)

A separate controlled 1,416-token document check restored the opening 1,024 tokens. Warm B took 1.064 s in prefill against 3.143 s for identical cold B. The default grid restored zero at that length. The 6,186-token variant restored 6,144 tokens in 0.219 s against 12.801 s cold. Every response returned the same correct marker. [Request counters and binary hashes](evidence/short-prefix.json)

## Expert verification on the installed engine

Two fresh seeds per workload compared the default bucketed expert verifier (mode 0) with the alternative grouped path (mode 1). Both used the same installed binary, weights and sampling settings. Each timed trial had a new tenant. The modes ran in reverse order on the second seed after a separate warm-up for each. Each single-client conversation continued for 16 tickets. The concurrent trial ran eight independent tickets per seed with four clients and compared every case's input hash. P95 uses the nearest rank across all tickets in each arm. [Per-ticket results and protocol](evidence/expert-verification.json)

| Workload and verifier | Correct tickets | Output tokens | End-to-end tok/s | Correct tickets/min | P95 ticket |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single client, default | 32/32 | 9,626 | 101.29 | 20.20 | 6.31 s |
| Single client, alternative | 32/32 | 4,805 | 81.63 | 32.62 | 5.65 s |
| Four clients, default | 15/16 | 937 | 11.14 | 10.70 | 23.36 s |
| Four clients, alternative | 16/16 | 913 | 11.50 | 12.10 | 21.60 s |

The two default single-client trials reached 101.53 and 101.11 end-to-end tok/s. The existing six-seed trial with the same compact reporting contract measured 86.08 tok/s and passed 96/96. On the two new seeds, the alternative generated 50.1% fewer tokens while preserving every task grade. Correct tickets per minute rose 61.5%. With four clients the gain was 13.0%. The additional pass recovered a repeated tool call after the observation. Output trajectories varied across modes, so these comparisons measure task completion as well as kernel execution. Production continues to select mode 0 by default. [Earlier six-seed trial](evidence/recurrent-compact.json) · [Reproduction flags](evaluation.md)

An independent, untimed two-ticket conversation sampled the last MoE layer with the default verifier. Across 46 observed rounds, the runtime formed 1,612 groups from 2,504 expert/row pairs, or 1.55 pairs per group. This observes an existing weight-reuse opportunity in the production path. Measuring actual DRAM traffic requires hardware counters. [Routing sample](evidence/expert-verification.json) · [Native grouping](../native/nanoattention/src/mega/exec.zig)

## Packaged model quality

| Dataset, reasoning off | Complete cases | Case detail |
| --- | --- | --- |
| Agent work orders | 4/4 | Exact tool, arguments, final status and newly generated receipt |
| GSM8K fixed test subset | 8/8 | Eight fixed row IDs, exact numeric grade |
| Aider Python | 0/3 | Installed operator build passed 9/12 Transpose, 21/25 Wordy and 15/31 Bowling tests after the repair budget. |
| Ten-turn ledger | 2/2 | Installed operator build completed both ten-turn cases and final audits. The previous package passed 1/2. [Case records](evidence/evoninfer-quality.json) |

In a separately sourced BFCL V4 multi-turn check, the six stock and packaged input hashes matched. Stock passed case 105. The packaged integration passed 82 and 164 and lost 105. The official grader identified a tool execution-response mismatch on 105. The result is 1/6 stock and 2/6 packaged, with a baseline regression. Rows 93, 110 and 173 failed both arms. This prevents a broad multi-tool quality-preservation claim. [Stock BFCL](evidence/bfcl-stock.json) · [Packaged BFCL](evidence/bfcl-packaged.json) · [Published BFCL methodology](https://gorilla.cs.berkeley.edu/leaderboard.html)

These results apply to the included fixtures and inference settings. An earlier research comparison on three independent BFCL multi-turn cases declined from 2/3 to 1/3. General multi-tool quality remains an open issue. A separate low-reasoning run with the same 3,072-token budget completed 0/3 Aider exercises and consumed all 3,072 output tokens on both attempts for each exercise. No unit tests ran on those attempts. [Low-reasoning Aider](evidence/shipped-code-low.json) · [Packaged model grades](evidence/shipped-quality.json) · [Previous candidate grades](evidence/quality-before-final-repair.json) · [Historical BFCL results](evidence/independent-tools-research.json)

## Short-grid release experiment

With the optional 1,024-token opening checkpoint, four completed four-client seeds passed 31/32. Previously passing stock ticket 2 of seed 1209 repeated a tool call after its observation. The default 2,048-token grid remains the released setting. The fifth seed was interrupted to release a duplicate benchmark worker. Only the four complete pairs are published. The new ownership guard rejects this collision before loading weights. Measurements of the earlier qualified binary above remain historical. [All completed pairs](evidence/short-grid-agents.json)

## Software and hardware qualification

| Check | Result |
| --- | --- |
| Official OpenAI SDK | Models listed. Normal and streamed Chat and Responses passed. Explicit JSON-object format passed on both APIs. |
| Pi harness | A real read-only tool recovered a freshly generated file receipt from a temporary workspace. |
| Long prefix | All three answers were correct. Cold A prefill 11.206 s, warm B 0.204 s with 6,144 aligned tokens restored, identical cold B 12.280 s. |
| Python and browser | All 77 local tests passed, including the API, EvonWork, same-timestamp package upgrades and Chromium at 1360 × 900 and 390 × 844. The Playground workflow tests both protocols, a two-turn tool call, cancellation, disabled tracing, wire errors and UTF-8 split across events. |
| Fusion and Lean | Six Rust tests passed, and the native build completed the Lean binding checks. |
| Clean checkout | Source build produced the arm64 native binary. Python installation and bundled fixture verification passed. |
| Native stock v0.3.75 | 182/192 passed. Ten test groups failed on this GPU. |
| Integrated native v0.3.75 | The operator build passed 193/203 under a 4 GiB test buffer ceiling. Its ten failing groups match stock. Wave 14 passed a separate isolated rerun. A previous revision passed 191/202 and also failed Wave 14. Numerical reproducibility remains under investigation. [Current test identities](evidence/operator-native-tests.json) |
| Desktop and engine distributions | The native window and its independent sidecar launched. The ad-hoc signature, mounted DMG and extracted inference archive passed local checks. The extracted engine served the SDK, Pi, prefix and shipped-quality measurements. |

The installed English Playground completed a traced two-turn CI exchange. The second turn returned the fixture's status and receipt. A raw, non-streaming Responses request for bundled GSM8K case `gsm-0` returned the correct numerical answer. Each of the three calls has a distinct linked execution timeline. A newly issued application credential also completed real inference, received 403 on management access and 401 after revocation. [Playground records](evidence/playground-live.json) · [Credential check](evidence/application-key-live.json) · [API inspector](assets/studio-api-debug.png)

The current installed engine also passed the official SDK's four transports, both JSON-object operations and the real Pi file-read task. Its 6,186-token check restored 6,144 tokens and reduced prefill from 12.295 s for cold B to 0.245 s for warm B. All three answers were correct. [Installed protocol and prefix verification](evidence/evoninfer-live.json)

The ten shared native failures include Inkling, vision and Qwen4 fast kernels. Numerical parity, hosted CI, Developer ID signing, notarization and independent installation remain public release gates. [Native test identities](evidence/native-tests.json) · [Packaged protocol and prefix record](evidence/live-sdk-prefix.json) · [Requirements board](../project/STATUS.md)
