# NANO-022 · Quality-preserving speed and throughput

**Priority** P1 · **Owner** Runtime and Quality · **Milestone** Validation

**December 11 release-source validation.** The freshly compiled, opt-in profile passed both four-client cohorts at 43.24 correct jobs/min overall (64/64) against cached nanoattention at 27.30 (51/64). Two single-client holdouts passed 32/32 at 103.42 end-to-end tok/s pooled. Promotion is blocked by six quality regressions. Replay the tool-receipt and arithmetic failures with matched default and throughput settings, then isolate the first differing turn before changing a kernel. [Timing review](../../docs/performance/experiments/m2max-source-profile-integration/review.json) · [Independent grades](../../docs/performance/experiments/m2max-release-source-workloads/review.json)

Track single-stream generation separately from complete tool-using workflows. The historical four-to-eight-slot evaluation and the latest stock-versus-fused study use different controls. An engineering improvement can be accepted for its measured workload only.

**Reproduce.** Run the paired harness with a frozen seed list, stock source and binary, matching model weights, reasoning, context, cache state and case identities. Include a second seed, a long-prefix control and the public code/ledger fixtures. Record per-case pass rates, p95, output tokens and elapsed time. Log failed attempts in the technical report.

**Current evidence.** On four clients, stock passed 25/32 and the integrated build passed 32/32. Weighted correct jobs per minute rose from 3.499 to 11.712 with all stock passes preserved. A new paired holdout contributed eight of the 32 tickets. [Paired trials](../../docs/evidence/qualified-agents.json) · [Single-client trials](../../docs/qualification.md)

**Installed expert-mode comparison.** On two additional seeds the default verifier scored 32/32 at 101.29 end-to-end tok/s. The prior six-seed compact run scored 96/96 at 86.08 tok/s. Four concurrent clients on two matched seeds delivered 10.70 correct tickets/min with mode 0 and 12.10 with mode 1, retaining all 15 default passes and gaining one. Broader single-client qualification and a further 40% improvement over the installed default remain open. [Case grades and reproduction](../../docs/qualification.md#expert-verification-on-the-installed-engine)

**Acceptance.** At least 40% more correct jobs/minute on the declared agent workload, preservation of every baseline pass, and no precision shortcut that changes the expected outcome. The single-stream end-to-end 100 tok/s target has its own gate. A 100+ decode result does not close it.

**M2 Max specialization.** The model-specific embedded profile delivered 15.27 correct jobs/minute against 10.71 on four matched four-client seeds, retaining all 32 passes. One baseline worker recovery affected the pooled +42.6% result. Excluding that seed symmetrically gives +20.7%. Two recurrent seeds passed 32/32 at 95.99 end-to-end tok/s, with fewer correct jobs per minute than the control. The profile is opt-in. [Case grades and numerical controls](../../docs/qualification.md#qwen4-on-the-38-core-m2-max)

**Cached competitor and blocking review.** On a fresh eight-seed sweep, the M2 Max candidate passed 64/64 at 35.61 correct jobs/min. Upstream nanoattention 0.3.77 with its 12 GiB cartridge cache passed 49/64 at 22.67. Both the development and held-out four-client groups cleared the 40% and latency thresholds. The wider suite found a single-client output-budget abort, a lost ledger, reduced code-test counts and lost BFCL cases. The profile is ineligible for general promotion. [Per-case evidence, first principles and reproduction](../../docs/performance-acceptance.md)

## Recurrent record reproduction

The original worker passed 32/32 in a 26.56 correct jobs/min replay after an observed 48.37. Extra generated tokens dominate the elapsed-time increase. With the same frozen state and predecessor IDs, eight-row target verification emitted both observed token choices in each of two fresh processes. Six of 48 eight-row emissions chose the alternative token. All eight interleaved four-row controls agreed. [Confirmation study](../../docs/performance/experiments/recurrent-eight-row-confirmation/review.json)

The December 11 fixed-width follow-up compared three expert modes across 72 matched pairs. Each mode produced 24 distinct logit vectors and emitted the alternative token once in 24 trials. Switching the expert path did not stabilize the output. Investigate the eight-row operations shared across all three modes. [Expert-mode comparison](../../docs/performance/experiments/recurrent-eight-row-expert-modes/review.json)
