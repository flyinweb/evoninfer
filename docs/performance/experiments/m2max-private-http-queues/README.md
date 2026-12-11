# Four real HTTP clients on one M2 Max model

The service graded two-turn CI tickets on the 38-core GPU, 96 GiB M2 Max with Qwen4-35B-A3B Q4 and DFlash2. Each arm started with an empty workspace and the same ordinary warmup. Four independent clients sent eight tickets with a common 160-line runbook. The measured wall time includes the first prefill, tool calls and graded completions.

The experimental adapter routes a conversation back to its lane, even when another request is ready. Four native socket pairs connect the ordinary HTTP server to one weight owner. Each lane owns its mutable target and draft state and Metal queue. The owner computes missing prefix blocks under a lock. An exact token and scope match permits restoration into a private lane before decoding.

## Single model warmup

All six external warmups and 48 tickets passed in the second study. All arms passed the outside-load rules and reused 22,659 prefix tokens. The model-owner policy issued one initialization per process. The per-lane policy issued four, including three after scored work had arrived.

| Seed | Policy | Correct jobs/min | Ticket P95 |
| --- | --- | ---: | ---: |
| 1217, development | Serial service | 51.47 | 6.28 s |
| 1217, development | Four lane warmups | 46.76 | 7.41 s |
| 1217, development | One owner warmup | 53.13 | 6.47 s |
| 28301, holdout | Serial service | 50.12 | 6.56 s |
| 28301, holdout | Four lane warmups | 48.22 | 7.57 s |
| 28301, holdout | One owner warmup | 55.63 | 6.03 s |

Every generated turn matched its per-lane warmup control. Against the serial service one development reply had a different token sequence and passed the same grader. Development missed the throughput and P95 thresholds. The holdout result covers eight tickets from one seed. [Decision and limitations](../m2max-http-owner-warmup/review.json) · [All HTTP cases and native exchanges](../m2max-http-owner-warmup/attempts/20261211T210603Z-a2a712cf/cases.json)

For development, 3.683 s of the 9.034 s trial elapsed between the first scored native send and the first decode start. The corresponding holdout interval was 3.704 s of 8.628 s. Decode intervals from at least two requests overlapped for 4.417 s and 3.766 s, respectively. To reproduce these durations, select the `owner-warm-http` frames with a request ID, then sweep the intervals from `decode_started` through `decode_started + decode_seconds`. These host timestamps include GPU waits. The next trace needs the verifier's actual proposal widths and readiness times to count opportunities for a shared forward pass.

The preceding 32-ticket study isolated private queues with independent warmups. Total HTTP queue time dropped below three milliseconds in each private arm. Request intervals include time waiting for a shared prefix and for GPU completion. Their overlap measures actual outstanding requests. [First study and load exclusions](review.json) · [Per-case evidence](attempts/20261211T205942Z-8624fd5c/cases.json)

The public copy of that first ledger replaces two native startup preset filenames with `<local preset>`. The original case file and receipt remain in the reference Mac's content-addressed store. The review lists their SHA-256 digests. The journal verifies the transformation against the original Git revision and rejects changes to case data. [Publication record](review.json)

## Reproduction

Use the implementation commit in the selected receipt. Both studies used the same native executable and strict Metal bundle. On the reference Mac, the receipt lists the content-addressed copies of the worker and Metal archive. The input hashes also identify the fusion library, preset and weight catalog. [First receipt](attempts/20261211T205942Z-8624fd5c/receipt.json) · [Owner-warmup receipt](../m2max-http-owner-warmup/attempts/20261211T210603Z-a2a712cf/receipt.json)

Set `PRIVATE_JOB_BUILD` to the reviewed queue-local build and `NANO_TARGET_DIR` and `NANO_DRAFT_DIR` to the catalog-matching model directories. Make the pinned Zig and Lean toolchains available on the path. The native build directory must be new. [Queue-local native reference](../m2max-cross-slot-tool-jobs/review.json)

```sh
export EVON_BASE_BUNDLE="$PRIVATE_JOB_BUILD/bundle"
export EVON_LAYOUT_BUILD="$PWD/.build/http-queues-reproduction"
uv run --locked python scripts/experiments/build_m2_gate.py \
  --output "$EVON_LAYOUT_BUILD" --reference-build "$PRIVATE_JOB_BUILD" \
  --variant private-lanes --queue-local --http-queues
uv run --locked python scripts/perf_journal.py run m2max-private-http-queues
```

For the six-arm comparison, use the second receipt’s checkout and point `EVON_LAYOUT_BUILD` at the same absolute build directory.

```sh
uv run --locked python scripts/perf_journal.py run m2max-http-owner-warmup
```

The second driver checks the executable against the reviewed first study before measuring. Each run saves the generated token hashes by HTTP request ID, native lane, process ID and case. The standard quality and repeatability requirements apply to a full eight-seed performance claim.
