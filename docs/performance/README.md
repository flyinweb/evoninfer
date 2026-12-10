# Performance experiments

A performance change earns its place when another engineer can explain what changed, reproduce the work, find the first regression and decide whether to ship it. Each study has a plan, its attempts and a review. Keep the fastest observation, the repeated range and the signed installer's result under their own workload and build identities.

## Additional throughput over EvonInfer on M2 Max

The reference source completed 64 CI tickets at 43.24 correct jobs/min. An additional 40% requires 60.53 pooled, 62.60 on development and 58.59 on holdout. Each crossover also has a fresh EvonInfer control. Keep the eight seeds, four clients, context, grader, Q4 target and DFlash2 draft fixed. [Reference case ledger](../evidence/m2max-candidate-release-source-timing.json)

Run `make perf-uplift-lint UPLIFT_EVIDENCE=FIRST UPLIFT_REPEAT=SECOND` with two independently reviewed case ledgers. The check recomputes every cohort, checks all warmups, request IDs, fingerprints and tail latencies, and reads the experiment receipts. Running the target without arguments shows how the initial proposal study compares with the thresholds. Quality and signed releases retain their own checks.

The four-client crossover samples CPU use outside its process tree every three seconds. Two consecutive samples using at least a quarter of the host's logical CPU capacity invalidate the arm. The ledger retains completed tickets, warmups and aggregate CPU percentages. Timing resumes with a new attempt when the host is idle. These samples detect sustained CPU contention. GPU-only background work needs separate observation.

For a predeclared study with `--retry-contended-pairs`, monitoring covers the timed API calls after warmup. A busy seed restarts from its first arm in the same order with fresh workers. The ledger keeps the excluded pair and takes the first qualifying pair at each seed. A wrong grade or failed warmup from any excluded pair also disqualifies promotion. [Paired service protocol](experiments/m2max-resident-quiet-pairs/plan.json)

| M2 Max source experiment | Measured outcome | Engineering decision |
| --- | --- | --- |
| Verify an unambiguous tool argument in the same target block | Four clients completed 64/64 at 48.15 correct jobs/min. The fresh control completed 63/64 at 43.83. Holdout P95 grew from 7.298 s to 7.419 s. | Keep the policy experimental. Its 9.9% paired gain falls short of the additional 40%. [Paired timing](experiments/m2max-verified-argument-block/review.json) |
| Run the argument policy on independent workloads | Agent tools passed 4/4, GSM8K 8/8 and recurrent jobs 32/32 at 109.99 end-to-end tok/s. Three release floors failed, including Wordy, Bowling and BFCL case 105. | Preserve each grader's result. Review code and tool use separately before enabling the policy. [Independent workloads](experiments/m2max-argument-workloads/review.json) |
| Change the Q4 expert gate's register, shared-memory or operand layout | Register loading retained every score but took 5.39 s on 3,268 tokens against 4.49 s. FP16 tile operands changed every final score for that prompt. | Keep the existing FP32 path. [Register test](experiments/m2max-q4-register-prefill/review.json) · [Tile precision test](experiments/m2max-q4-tile-precision/review.json) |
| Recheck native state after rejecting a speculative response | Two incumbent workers returned the same first 34 tokens and differed on 56 of 102 target tensors. Stable expert ordering and extra Metal dispatch barriers also left state differences. | Check subsequent turns as well as the first answer and exact cache position. [State replay](experiments/m2max-joint-state-replay/review.json) · [Ordering experiment](experiments/m2max-routing-order/review.json) |

At 64/64, the historical 40% target allows 63.44 s of total wall time. The verified-argument candidate used 79.75 s, leaving 16.31 s to remove. Its eight cold requests spent 31.93 s in native prefill. The other 56 first turns spent 9.96 s in prefill and 11.86 s in decode. The 64 continuations spent 7.88 s in prefill and 14.87 s in decode. These are sums of reported phase times. The release gate scores the actual wall clock. [Request-level timing](experiments/m2max-verified-argument-block/attempts/20261210T194555Z-fa8f00e9/cases.json)

## What we learned from the M2 Max record

The December 8 control completed 32 recurrent tickets in 39.69 s with 3,502 generated tokens. The December 10 replay used the same native executable inside the Preview 2 frontend, passed the same 32 tickets and used 7,539 tokens in 72.28 s. Native decode time grew from 23.58 s to 54.71 s. That accounts for 31.14 s of the 32.59 s wall-time difference. The highest-value investigation is the extra generation and its propagation through the conversation. The original first divergent token and exact verifier decisions cannot be recovered. [Reconstructed plan and review](experiments/m2max-recurrent-metal/review.json) · [Case-level replay](../evidence/preview2-recurrent-diagnosis.json)

| Engineering question | Evidence | Decision |
| --- | --- | --- |
| Which implementation produced 48.37 correct tickets/min? | The default control. Fixed dimensions scored 20.34 and embedded draft weights scored 42.68 in the same experiment. | Retain the observed control score with its date and conditions. Per-feature credit needs its own comparison. [Metal study](experiments/m2max-recurrent-metal/plan.json) |
| Does disabling DFlash2 early cutting restore a repeatable trajectory? | Both settings diverged on the same first request in a fresh four-arm experiment. Two warmed off arms used 686 and 1,248 tokens for the same four successful tickets. | Reject sufficiency. Trace the first divergent verifier step. [Decision and both blocks of runs](experiments/recurrent-dflash-early-cut/review.json) |
| Can the four-client profile ship on its pooled 41.2% gain? | It passed 96/96. Two of three cohorts missed their throughput threshold. | Keep it experimental while testing shared-prefix prefill and quality on the working artifact. [Four-client review](experiments/m2max-four-client-cache/review.json) |

## Plan and run an experiment

1. Give the study a directory in `docs/performance/experiments/`. Write `plan.json` before timing. Name the suspected bottleneck, the one change being tested, the baseline, frozen controls, the primary metric and the observation that would disprove the hypothesis. For a multi-change profile, name the components and treat the measured effect as a combined result. Commit the driver and plan when starting a new record attempt. [Runnable plan](experiments/recurrent-dflash-early-cut/plan.json)
2. Use a fresh worker and a private cache for each independent measured arm. Record cold and warm conditions separately. Predeclare seeds, order, correctness floor and replicate count. Use an alternating order and repeat the baseline itself to measure its variance. Hold out new tickets before tuning. For a sustained-performance claim, repeat under sustained load and record pressure, swap and power conditions.
3. Run the declared command through the journal. It creates an exclusive attempt directory, fingerprints the binary and named inputs, records the source revision and working-copy changes, and executes the argument vector. It stores the exit status, measured bytes and before/after hardware conditions. A retry gets a new directory. The benchmark owns grading and per-case telemetry. Use synthetic or redistributable cases and include only non-secret flags in a checked-in plan.

```sh
export EVON_PERF_BUILD=/path/to/verified/build
export EVON_PERF_TARGET=/path/to/Qwen4-35B-A3B-4bit
export EVON_PERF_DRAFT=/path/to/Qwen4-35B-A3B-Dflash2
uv run --locked python scripts/perf_journal.py run recurrent-dflash-early-cut
make perf-journal-lint
```

The example expects the original worker for a historical replay. Verify its SHA-256 against the Metal study before comparing those results. The driver verifies every target and draft file against the model lock. A different build belongs in a new plan with its own baseline identity.

To repeat a specific attempt, check out the receipt's `commit` into a separate worktree, apply its recorded source patch if present and verify every `inputs_sha256` entry. For the second DFlash2 block the clean checkout is `66073da9891eeeacad5b1f00b87587fdfa2724c5`. Use the original worker and fusion objects for that attempt. The recorded command writes a new case file on each run.

Add `"retain_inputs": ["timed_worker", "fusion"]` to a new plan to keep the exact executables outside temporary build directories. To preserve files from an existing plan, run `uv run --locked python scripts/perf_journal.py pin recurrent-dflash-early-cut timed_worker fusion`. On the reference Mac this has preserved the recovered December 8 worker and the fusion library used in the December 10 diagnostic. Each object lives under its SHA-256 in `~/Library/Application Support/EvonWork/Performance/objects`. Set `EVON_PERF_ARTIFACTS` to use a backed-up location. For replay, copy each object to the input path declared by the plan. The receipt supplies the digest for each role.

4. Start the review at the user-visible outcome. Pool correct jobs over all wall time, count failed jobs and report P95. Break elapsed time into queue, unmatched prefill, native decode, tool execution and other work. For recurring agents also compare output and reasoning tokens per turn, hint acceptance, retries and the first incorrect tool or receipt. For concurrent work, phase sums may overlap. Recheck the arithmetic against the critical path before assigning a bottleneck.
5. Write `review.json` with the observation, what the control establishes, remaining uncertainty, decision and the next discriminating experiment. Link the raw files and their SHA-256s. Map every finished attempt directory to the SHA-256 of its receipt under `attempts`. Preserve failed warmups, quality losses, partial runs and disappointing attempts. CI compares finished attempts against the base revision. An observed maximum may be published under the reference-record protocol. Describe stable performance with independent whole-cohort repetitions, their median and range, and the predeclared tolerance. A four-ticket probe supports a diagnosis.
6. Freeze the candidate and repeat on new holdout seeds. Check matched cached nanoattention, GSM8K, code assertions, tool contracts, long-history correctness and memory pressure. Qualify the exact signed, stapled DMG before changing a release claim. The 40% goodput, full-quality and tail latency gates remain workload-specific. [Acceptance criteria](../performance-acceptance.md) · [Release procedure](../../AGENTS.md)

## How the checks work

`make perf-journal-lint` verifies plans, decisions and the digests of their raw evidence. `make site-lint` also binds the selected single-client peak and the registered four-client profiles to the reviewed workload, profile and case file. A new public record requires an attempt from the reference Mac, recoverable source and a byte-for-byte match to the published case ledger. Historical exceptions identify the two pre-journal studies by original file digest. A pending investigation can keep running and a failing observation can be recorded.

For new signed recurrent measurements the grader fingerprints the message history and the returned assistant message and keeps the reported completion, reasoning and native phase counters for every attempted call. It computes the hashes after the timed workload, using ordered, length-prefixed UTF-8 messages and canonical transport call IDs. These are API-message fingerprints. Use the native diagnostic when token IDs or verifier behavior matter. It retains token fingerprints, counts and the position of a divergence without publishing reasoning text. [Recurrent grader](../../scripts/recurrent_agent.py) · [Native diagnostic](../../scripts/probe_recurrent_verification.py)

For a new installer record use `scripts/measure_release_site.py` as the planned command for its workload and pass `--output {output}`. Promote the resulting case file byte for byte into the matching website benchmark directory. A new benchmark-build claim needs its own workload, profile and reviewed raw case file.
