# NANO-022 · Quality-preserving speed and throughput

**Priority** P1 · **Owner** Runtime and Quality · **Milestone** Validation

Track single-stream generation separately from complete tool-using workflows. The historical four-to-eight-slot evaluation and the latest stock-versus-fused study use different controls. An engineering improvement can be accepted for its measured workload only.

**Reproduce.** Run the paired harness with a frozen seed list, stock source and binary, matching model weights, reasoning, context, cache state and case identities. Include a second seed, a long-prefix control and the public code/ledger fixtures. Record per-case pass rates, p95, output tokens and elapsed time. Log failed attempts in the technical report.

**Current evidence.** On four clients, stock passed 25/32 and the integrated build passed 32/32. Weighted correct jobs per minute rose from 3.499 to 11.712 with all stock passes preserved. A new paired holdout contributed eight of the 32 tickets. [Paired trials](../../docs/evidence/qualified-agents.json) · [Single-client trials](../../docs/qualification.md)

**Acceptance.** At least 40% more correct jobs/minute on the declared agent workload, preservation of every baseline pass, and no precision shortcut that changes the expected outcome. The single-stream end-to-end 100 tok/s target has its own gate. A 100+ decode result does not close it.
