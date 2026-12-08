# Local release qualification

Release 0.1.0, measured on an Apple M2 Max with 38 GPU cores and 96 GiB unified memory running macOS 26.6.2. The four-client comparison uses clean stock nanoattention v0.3.75 and the integrated v0.3.75 native engine. Detailed records preserve the binary and checkpoint revisions, input hashes, individual grades and timing.

## Correct agent throughput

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

## Packaged model quality

| Dataset, reasoning off | Complete cases | Case detail |
| --- | --- | --- |
| Agent work orders | 4/4 | Exact tool, arguments, final status and newly generated receipt |
| GSM8K fixed test subset | 8/8 | Eight fixed row IDs, exact numeric grade |
| Aider Python | 0/3 | Transpose 9/12, Wordy 21/25, Bowling 25/31 individual tests after the repair budget |
| Ten-turn ledger | 1/2 | 10/10 and 9/10 intermediate states. Both final audits were correct. |

In a separately sourced BFCL V4 multi-turn check, the six stock and packaged input hashes matched. Stock passed case 105. The packaged integration passed 82 and 164 and lost 105. The official grader identified a tool execution-response mismatch on 105. The result is 1/6 stock and 2/6 packaged, with a baseline regression. Rows 93, 110 and 173 failed both arms. This prevents a broad multi-tool quality-preservation claim. [Stock BFCL](evidence/bfcl-stock.json) · [Packaged BFCL](evidence/bfcl-packaged.json) · [Published BFCL methodology](https://gorilla.cs.berkeley.edu/leaderboard.html)

These results apply to the included fixtures and inference settings. An earlier research comparison on three independent BFCL multi-turn cases declined from 2/3 to 1/3. General multi-tool quality remains an open issue. A separate low-reasoning run with the same 3,072-token budget completed 0/3 Aider exercises and consumed all 3,072 output tokens on both attempts for each exercise. No unit tests ran on those attempts. [Low-reasoning Aider](evidence/shipped-code-low.json) · [Packaged model grades](evidence/shipped-quality.json) · [Previous candidate grades](evidence/quality-before-final-repair.json) · [Historical BFCL results](evidence/independent-tools-research.json)

## Software and hardware qualification

| Check | Result |
| --- | --- |
| Official OpenAI SDK | Models listed. Normal and streamed Chat and Responses passed. Explicit JSON-object format passed on both APIs. |
| Pi harness | A real read-only tool recovered a freshly generated file receipt from a temporary workspace. |
| Long prefix | All three answers were correct. Cold A prefill 11.206 s, warm B 0.204 s with 6,144 aligned tokens restored, identical cold B 12.280 s. |
| Python and browser | 59 tests plus 7 subtests passed, including Chromium at 1360 × 900 and 390 × 844. |
| Fusion and Lean | Six Rust tests passed, and the native build completed the Lean binding checks. |
| Clean checkout | Source build produced the arm64 native binary. Python installation and bundled fixture verification passed. |
| Native stock v0.3.75 | 182/192 passed. Ten test groups failed on this GPU. |
| Integrated native v0.3.75 | 191/202 passed. All ten stock failing groups recurred. A Wave 14 group also failed in this full run. The sixteen-row rewind fixture passed. |
| Desktop and engine distributions | The native window and its independent sidecar launched. The ad-hoc signature, mounted DMG and extracted inference archive passed local checks. The extracted engine served the SDK, Pi, prefix and shipped-quality measurements. |

The ten shared native failures include Inkling, vision and Qwen4 fast kernels. Numerical parity, hosted CI, Developer ID signing, notarization and independent installation remain public release gates. [Native test identities](evidence/native-tests.json) · [Packaged protocol and prefix record](evidence/live-sdk-prefix.json) · [Requirements board](../project/STATUS.md)
