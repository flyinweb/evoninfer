# Local release qualification

Apple M2 Max, 38 GPU cores, 96 GiB unified memory, macOS 26.6.2. The record distinguishes current release evidence, diagnostic candidates and the previous research build. The public distribution decision remains open.

## Measured agent throughput

| Comparison | Stock | Integrated runtime | Qualification |
| --- | --- | --- | --- |
| Before delivery-format correction, 4 concurrent clients, 2 seeds | 14/16, 3.930 correct jobs/min | 14/16, 11.040 correct jobs/min | +180.87%. One previously passing job failed, so this candidate missed the quality gate. |

Each job uses two API calls and a 160-line reference directory. The target must select the exact tool and return the injected receipt and status as JSON. The cold source and both arms receive identical hashed inputs and a separate generative warm-up. Report every discarded candidate and preserve per-case evidence. [Pre-correction results](evidence/before-json-delivery.json)

## Single stream and generalization

An initial v0.3.75 recurrent-agent run completed 39 of 48 requested jobs and generated 6,381 tokens. Throughput was 108.09 tok/s in native decoding and 68.79 tok/s across the tool conversations. A longer independent performance claim needs correct final outcomes as well as throughput. [Initial single-client record](evidence/recurrent-initial.json)

## Software qualification

| Check | Result |
| --- | --- |
| Live SDK | Official client successfully listed models and used non-streaming and streaming Chat and Responses. |
| Live Pi | A real read-only tool returned the file receipt from an isolated temporary directory. |
| Prefix accuracy | 6,144 aligned tokens restored. Both codes from separate cold scopes and the warm code matched the oracle. |
| Python and browser | 55 collected tests plus seven subtests passed, including real Chromium at 1360 × 900 and 390 × 844. |
| Fusion and Lean | Six Rust tests passed. Release build completed the Lean binding checks. |
| Native stock v0.3.75 | 182/192 passed on this GPU. Ten native groups failed. |
| Integrated native v0.3.75 | 191/202 passed. All ten stock failing groups recurred. A Wave 14 group also failed on this run. The sixteen-row rewind fixture passed. |
| macOS client | The native window launched and its own sidecar ran. Local ad-hoc signature and DMG checksum verified. The installer includes its runtime, built-in library, font and third-party license index. |

The native evidence lists each full test identifier. Failures span Inkling, vision and Qwen4 fast kernels. The additional Wave 14 failure involves a group of four optimized kernel comparisons; its specific dispatch needs isolation. This is an open numerical quality issue. Hosted CI and independent Gatekeeper acceptance are outstanding. [Native suite evidence](evidence/native-tests.json) · [Live protocol and prefix evidence](evidence/live-sdk-prefix.json) · [Issue board](../project/STATUS.md)
