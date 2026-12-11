# Cross-session expert projections on M2 Max

The first study replays a real Q4 expert projection. The second puts that optimization between the other Qwen operators in independent, concurrently executing tool jobs. Both use the 38-core M2 Max, 96 GiB of unified memory and the catalog-pinned Q4 target and DFlash2 draft.

| Measurement | Control | Candidate | Outcome |
| --- | --- | --- | --- |
| Four ready conversations, layer zero | One gate/up per lane | One gate/up over 124 rows, with GPU packing and scatter | 2.25× and 2.29× GPU throughput in opposite orders |
| Complete two-turn native jobs after a restored prefix | Concurrent private queues | The same queues pooling 39 gates per candidate | 28 timed jobs per arm in 16.596 s and 16.387 s. One of four cohorts passed |

All 168 completions across 84 transactions, including warmups, matched the two-turn grader references. The integrated candidate preserved the selected next token after both audited state boundaries. Regrouping floating-point operations changed the full state hashes. First-turn prefill grew from 222.6 to 302.5 ms per lane on average. The measured transaction runs cover five distinct development tickets and exclude HTTP admission and cold prefill. [Route records and slot-wise numerical verdicts](review.json) · [Transaction measurements, P95 and decision](../m2max-cross-slot-tool-jobs/review.json)

## Reproduce the projection

Use the Zig, Lean and Swift toolchains used by the native reference builds. Set `NANO_TARGET_DIR` and `NANO_DRAFT_DIR` to the verified local model directories. Set `PREFIX_CLOCK_BUILD` to the build from the reviewed submission study. Its archive SHA-256 is `d5e46e50785959f0c20db7b47c599247eb5b5249608d3f9359835ebf29c664b3`. Use a fresh build directory for each build command. [Reference archive and worker receipt](../m2max-early-submit-service/attempts/20261211T194151Z-6003aab6/receipt.json)

```sh
export EVON_LAYOUT_BUILD="$PWD/.build/cross-slot-capture"
export EVON_CROSS_SLOT_PROBE="$PWD/.build/cross-slot-projection"
uv run --locked python scripts/experiments/build_m2_gate.py \
  --output "$EVON_LAYOUT_BUILD" --reference-build "$PREFIX_CLOCK_BUILD" \
  --variant wide-cold --prefill-clock --route-capture
swiftc -O scripts/experiments/m2max_cross_slot_experts.swift -o "$EVON_CROSS_SLOT_PROBE"
uv run --locked python scripts/perf_journal.py run m2max-cross-slot-experts
```

Each case stores the valid rows of each layer in execution order. Decode `routes_u8_base64` as bytes. For each entry in `geometry`, consume `rows * 8` bytes of expert IDs beginning at the reported `row0`. The last layer executes one row. The driver also checks all 248,320 scores and the complete target and draft checkpoints for each captured suffix. Activation files are generated in a private temporary directory from the pinned inputs.

## Reproduce the native transactions

Set `PRIVATE_JOB_BUILD` to the reviewed queue-local tool-job build. Its bundle supplies the compiled pipelines for this worker. The driver verifies the complete bundle against the independently reviewed private-queue record before loading model data. [Reference worker and archive](../m2max-queue-local-tool-jobs/attempts/20261211T004443Z-3f1445b9/receipt.json)

```sh
export EVON_BASE_BUNDLE="$PRIVATE_JOB_BUILD/bundle"
export EVON_LANES_BUILD="$PWD/.build/cross-slot-jobs"
export EVONINFER_BUILD="$EVON_LANES_BUILD"
uv run --locked python scripts/experiments/build_m2_gate.py \
  --output "$EVON_LANES_BUILD" --reference-build "$PRIVATE_JOB_BUILD" \
  --variant private-lanes --queue-local --cross-slot-experts
uv run --locked python scripts/perf_journal.py run m2max-cross-slot-tool-jobs
```

The control and candidate both grant all ready lanes concurrently. Every candidate lane executes the first warm forward with measured cross-queue synchronization and private downstream state. The ledger stores each native observation, full completion digests and both state comparisons. The first two rounds in every process are warmups. [Integration plan and decision rule](../m2max-cross-slot-tool-jobs/plan.json)
