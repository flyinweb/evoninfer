# Static projection plans for Qwen4-35B-A3B

The experiment asks which parts of a routed query can be decided before a
token arrives. We keep the router, quantized bytes, prompt, tool contract
and cache policy fixed within each shader pair. Each chosen expert and its
row count still come from the current activations. No previous token's expert
selection substitutes for a live routing decision.

## Count before specializing

An instrumented Metal module counted assignments on the frozen cold Agent
task. Its first startup failed during the tool self-check with HTTP 502.
The next build kept the diagnostic buffers alive through command completion
and passed all three profiles. This implicates buffer lifetime without
isolating the failure. Only occupancy is taken from the instrumented run.

[Plan](experiments/qwen-thin-occupancy/plan.json) ·
[Failed attempt](experiments/qwen-thin-occupancy/attempts/20261218T060140Z-ed7803a2/receipt.json) ·
[Histograms](experiments/qwen-thin-occupancy/attempts/20261218T060314Z-63bc68b7/cases.json) ·
[Review](experiments/qwen-thin-occupancy/review.json)

| Profile | Microbatch | Full maps | Active experts with 1–8 rows | Rows rounded to 16 | Rows rounded to 8 | Reduction |
|---|---:|---:|---:|---:|---:|---:|
| IQ1_S, 16 GiB | 512 | 6,084 | 43.52% | 34,535,184 | 29,155,392 | 15.58% |
| IQ2_XXS, 32 GiB | 256 | 12,519 | 57.11% | 44,511,888 | 33,657,696 | 24.38% |
| IQ1_S, 16 GiB | 2,048 | 1,404 | 25.63% | 25,355,760 | 24,050,736 | 5.15% |

Each histogram key identifies token count, contraction width and GGML type.
The table excludes remainder batches. For each map, the 256 bins must sum to
eight routes per token. For a panel of N rows, round N up to the next
multiple of the row granularity and sum across all panels. This counts
issued rows without weighting for projection shape, bandwidth, barriers,
thread occupancy or other operators. A 24% reduction here cannot predict a
24% reduction in prompt latency.

## Execution choices

* **Scatter.** Unroll the eight slots. Compute group sizes, exclusive offsets
  for rows and tiles, then scatter original row IDs into the expert groups.
  This replaces per-expert scans with two visits to each selected slot.
  Atomics can change the within-group order. The output index retains the
  token and slot. The fast path requires 256 experts, top eight, a
  256-thread group and SIMD width 32. Other layouts use the original map.
* **Static projection.** Keep the reference map. Add the K dimension to the
  pipeline key and specialize the non-tensor indexed shader for K of 512
  or 2,048 with the six tested quantization types. Decode the next packed
  fragment before the current matrix operations. Four products are unrolled
  per eight rows. The last partial panel can omit four products and stores.
  All threads still participate in barriers. Lookahead can increase register
  pressure. It has no SSD I/O or speculative expert loading.
* **Wider batch.** Keep both original kernels. Change IQ2 prompt batching in
  a child process only. The logical batch and microbatch move from 512/256
  to 2,048/2,048. Wider batches may reduce panel padding and repeated reads
  at the cost of more workspace. Prompt grouping can change floating-point
  results, so the literal edit is graded again.

## Measurement contract

One 38-core M2 Max with 96 GiB runs the source reader. Hardware discovery
is overridden in isolated workers. The 12 and 24 GiB engine limits are real.
The physical SSD, available file cache and GPU bandwidth remain those of
the host. These trials cannot qualify a physical 16 or 32 GiB Mac or a
signed installer.

Each arm starts a fresh worker. A single client runs the
[Agent and Code fixtures](agent-code-32k.md) under distinct owners. The
first call reuses zero tokens. The OS file cache can stay warm. A 32,768
token window reserves 4,096 output tokens on every call. Compare only
within each pair, with greedy sampling, reasoning off, target only, two
recurrent checkpoints and 64 MiB of PLE cache. The harness checks the live
worker flags and the loaded Metal library by PID. Every other library and
the server executable must match the control.

Each task requires a valid action, exact tool receipt and later recall.
The Code grader additionally checks literal whitespace. First prefill is
server time. API wall includes the three requests through the last stream
marker, excluding worker startup, self-check and local grading. Output rate
counts only actual emitted tokens. A pair advances to replication if
both cold prefills improve, combined prefill falls at least 3%, combined
API wall falls and both tasks pass under the memory guard. A single order
cannot promote a change.

## Fixed top-eight routing

[Plan](experiments/qwen-thin-scatter-ab/plan.json) · [Cases](experiments/qwen-thin-scatter-ab/attempts/20261218T060648Z-97f86469/cases.json) · [Receipt](experiments/qwen-thin-scatter-ab/attempts/20261218T060648Z-97f86469/receipt.json) · [Review](experiments/qwen-thin-scatter-ab/review.json)

| Profile | Batch | Module | Task | Input | Prefill s | First s | Next two s | Reused tokens | Follow-up tok/s | All tok/s |
|---|---:|---|---|---:|---:|---:|---:|---|---:|---:|
| IQ1 | 512 | base | Agent | 27,703 | 50.30 | 50.87 | 1.28 | 27,735 / 27,788 | 24.23 | 1.23 |
| IQ1 | 512 | base | Code | 27,761 | 51.64 | 52.98 | 1.44 | 27,828 / 27,887 | 25.77 | 1.93 |
| IQ1 | 512 | scatter | Agent | 27,703 | 49.22 | 49.85 | 1.05 | 27,735 / 27,788 | 29.50 | 1.26 |
| IQ1 | 512 | scatter | Code | 27,761 | 49.98 | 51.25 | 1.11 | 27,828 / 27,887 | 33.37 | 2.01 |
| IQ2 | 256 | base | Agent | 27,703 | 55.64 | 56.27 | 0.98 | 27,735 / 27,788 | 31.68 | 1.12 |
| IQ2 | 256 | base | Code | 27,824 | 57.06 | 58.47 | 1.29 | 27,891 / 27,950 | 28.70 | 1.76 |
| IQ2 | 256 | scatter | Agent | 27,703 | 55.08 | 55.71 | 1.01 | 27,735 / 27,788 | 30.68 | 1.13 |
| IQ2 | 256 | scatter | Code | 27,824 | 56.62 | 58.18 | 1.10 | 27,891 / 27,950 | 33.52 | 1.77 |
| IQ1 | 2048 | base | Agent | 27,703 | 44.79 | 45.41 | 0.98 | 27,735 / 27,788 | 31.77 | 1.38 |
| IQ1 | 2048 | base | Code | 27,761 | 45.94 | 47.27 | 1.42 | 27,828 / 27,887 | 26.03 | 2.16 |
| IQ1 | 2048 | scatter | Agent | 27,703 | 44.28 | 44.90 | 0.96 | 27,735 / 27,788 | 32.35 | 1.40 |
| IQ1 | 2048 | scatter | Code | 27,761 | 45.13 | 46.42 | 1.27 | 27,828 / 27,887 | 29.08 | 2.20 |

Positive reductions mean less time. Peak is the sampled worker footprint under the engine guard.

| Profile | Batch | Test | Prefill reduction | API wall reduction | Control / test peak GiB | Screen |
|---|---:|---|---:|---:|---|---|
| IQ1 | 512 | scatter | 2.68% | 3.12% | 10.42 / 10.42 | Fail |
| IQ2 | 256 | scatter | 0.89% | 0.86% | 12.38 / 12.38 | Fail |
| IQ1 | 2048 | scatter | 1.46% | 1.60% | 10.51 / 10.52 | Fail |

## Static projection and batch size

[Plan](experiments/qwen-thin-tail-screen/plan.json) · [Cases](experiments/qwen-thin-tail-screen/attempts/20261218T062004Z-86490fd8/cases.json) · [Receipt](experiments/qwen-thin-tail-screen/attempts/20261218T062004Z-86490fd8/receipt.json) · [Review](experiments/qwen-thin-tail-screen/review.json)

| Profile | Batch | Module | Task | Input | Prefill s | First s | Next two s | Reused tokens | Follow-up tok/s | All tok/s |
|---|---:|---|---|---:|---:|---:|---:|---|---:|---:|
| IQ1 | 512 | tail | Agent | 27,703 | 74.58 | 75.34 | 1.05 | 27,735 / 27,788 | 29.41 | 0.84 |
| IQ1 | 512 | tail | Code | 27,761 | 76.25 | 77.68 | 1.51 | 27,828 / 27,887 | 24.46 | 1.33 |
| IQ1 | 512 | base | Agent | 27,703 | 49.29 | 49.91 | 1.12 | 27,735 / 27,788 | 27.65 | 1.25 |
| IQ1 | 512 | base | Code | 27,761 | 50.78 | 52.09 | 1.11 | 27,828 / 27,887 | 33.31 | 1.97 |
| IQ2 | 256 | tail | Agent | 27,703 | 84.60 | 85.24 | 1.08 | 27,735 / 27,788 | 28.82 | 0.74 |
| IQ2 | 256 | tail | Code | 27,824 | 86.71 | 88.11 | 1.22 | 27,891 / 27,950 | 30.45 | 1.18 |
| IQ2 | 256 | base | Agent | 27,703 | 55.33 | 56.09 | 1.23 | 27,735 / 27,788 | 25.20 | 1.12 |
| IQ2 | 256 | base | Code | 27,824 | 56.72 | 58.07 | 1.31 | 27,891 / 27,950 | 28.34 | 1.77 |
| IQ1 | 2048 | tail | Agent | 27,703 | 68.05 | 68.81 | 1.06 | 27,735 / 27,788 | 29.21 | 0.92 |
| IQ1 | 2048 | tail | Code | 27,761 | 70.09 | 71.65 | 1.23 | 27,828 / 27,887 | 30.11 | 1.44 |
| IQ1 | 2048 | base | Agent | 27,703 | 44.73 | 45.41 | 1.29 | 27,735 / 27,788 | 24.08 | 1.37 |
| IQ1 | 2048 | base | Code | 27,761 | 45.71 | 46.99 | 1.08 | 27,828 / 27,887 | 34.34 | 2.18 |
| IQ2 | 2048 | base | Agent | 27,703 | 44.76 | 45.39 | 0.99 | 27,735 / 27,788 | 31.22 | 1.38 |
| IQ2 | 2048 | base | Code | 27,824 | 45.76 | 47.11 | 1.31 | 27,891 / 27,950 | 28.22 | 2.17 |

Positive reductions mean less time. Peak is the sampled worker footprint under the engine guard.

| Profile | Batch | Test | Prefill reduction | API wall reduction | Control / test peak GiB | Screen |
|---|---:|---|---:|---:|---|---|
| IQ1 | 512 | tail | -50.72% | -49.27% | 10.42 / 10.42 | Fail |
| IQ2 | 256 | tail | -52.89% | -50.51% | 12.38 / 12.38 | Fail |
| IQ1 | 2048 | tail | -52.74% | -50.63% | 10.51 / 10.51 | Fail |
| IQ2 | 2048 | wide vs 256 | 19.21% | 18.76% | 12.38 / 12.49 | Pass |

### Interpreting the time budget

On the IQ1 2,048 control in the second study, the cold Agent task emits
64 tokens over three calls. Its 44.73 s first prefill alone exceeds the
2.13 s budget at 30 output tokens/s. Follow-up calls reuse 27,735 and
27,788 tokens. The two controls at this batch size yield 31.77 and 24.08
output tokens/s on the two follow-ups alone. Their complete Agent results
are 1.38 and 1.37. The distinction matters for a short action with a long
repository snapshot. The [cold prefill budget](32k-cold.md) explains the
lower bound.

## Which part of the shader regressed?

[Factorial plan](experiments/qwen-thin-factorial/plan.json) ·
[Raw GPU timings](experiments/qwen-thin-factorial/attempts/20261218T063716Z-1a6d6c56/cases.json) ·
[Review](experiments/qwen-thin-factorial/review.json)

The standalone probe uses six packed formats and two projection shapes.
For each of the 12 shapes, the same 32 panels cover all tail sizes from
one to 32. A fixed permutation changes the row order. An extra output row
detects out-of-bounds writes. Every valid output must match the unmodified
shader bit for bit before timing. All nine pipelines run in cyclic order
then reverse cyclic order, for 18 timed commands each. The raw ledger
contains 1,944 GPU durations. Compilation and validation are outside them.

For each switch, compare median GPU duration with the switch enabled to
its disabled counterpart while holding both other switches fixed. This
gives four comparisons per shape. Positive changes mean longer time.

| Switch | Median time change | Slower pairs |
|---|---:|---:|
| Compile-time K | −0.16% | 12/48 |
| Decode one weight fragment early | +6.06% | 30/48 |
| Skip the second eight rows, including stores | +185.30% | 48/48 |

With all three switches off, the split four-product loops were within
0.01% of the original at the median. No combination met the criterion for
a new full-model run. This workload uses two synthetic experts in warm
buffers. No hardware counters measured spills, register usage or occupancy.
The GPU ratios cannot be used as end-to-end throughput ratios.

### Separate writeback from arithmetic

[Store study plan](experiments/qwen-thin-stores/plan.json) ·
[GPU timings](experiments/qwen-thin-stores/attempts/20261218T064217Z-3cf897b0/cases.json) ·
[Review](experiments/qwen-thin-stores/review.json)

The second factorial disables lookahead and independently varies K,
the conditional second load and four products, and the bound on the
temporary accumulator store loop. Every output still agrees bit for bit.

| Switch | Median time change | Slower pairs |
|---|---:|---:|
| Compile-time K | −0.05% | 21/48 |
| Variable store loop bound | +158.46% | 48/48 |
| Conditional loads and products | +8.63% | 48/48 |

The bound changes from a fixed eight to four or eight according to the live
panel size. This loop sits **after** the K loop, yet indexes the same eight
matrix accumulators used throughout it. Fixed indices allow the compiler
to treat them as separate values. The measurements do not tell us which
machine instructions or memory locations it chose.

### Hold written elements constant

[Writeback plan](experiments/qwen-thin-unroll/plan.json) ·
[GPU timings](experiments/qwen-thin-unroll/attempts/20261218T064602Z-087b006f/cases.json) ·
[Review](experiments/qwen-thin-unroll/review.json)

The final test writes exactly the same matrix elements to the same
locations. One pipeline loops four or eight times. The other unrolls
eight fixed indices and predicates the upper four stores. The dynamic
loop was slower in **48/48** matched comparisons, with a **160.71%**
median duration increase. This isolates the source-level loop structure.
Fixed indices recovered the regression but did not clear the 3% improvement
threshold over the original kernel. Keep the reference shader.

## Wider IQ2 replication

[Reverse plan](experiments/qwen-thin-iq2-reverse/plan.json) ·
[Cases](experiments/qwen-thin-iq2-reverse/attempts/20261218T063807Z-e3a7f30f/cases.json) ·
[Review](experiments/qwen-thin-iq2-reverse/review.json)

The reference shader ran with the larger batch first in a new process,
followed by a fresh smaller-batch worker. All four three-turn tasks passed.

| Order | Agent prefill, 256 → 2048 | Code prefill, 256 → 2048 | Combined prefill reduction | API wall reduction |
|---|---|---|---:|---:|
| Small first | 55.33 → 44.76 s | 56.72 → 45.76 s | 19.21% | 18.76% |
| Large first | 55.87 → 44.08 s | 57.17 → 45.74 s | 20.54% | 19.55% |

The measured study process changed the IQ2 batch table locally. The
subsequent CLI pilot expresses those settings directly. Reproduce the
configuration with verified local weights and the private b13104 reader.

```sh
uv run --locked evoninfer serve --gguf-prefill iq2-cold-32k --total-mib 24576
```

Expect IQ2_XXS, 2,048 prompt microbatch, 32,768 context, one slot, two
checkpoints, a 64 MiB PLE cache, Metal and no draft. This profile needs
24 GiB for the engine and at least 8 GiB outside it. The existing
`iq2-32k` profile keeps its 256-token microbatch. Neither experimental
shader is loaded. Automatic selection is unchanged.

A separate source CLI smoke test used the real 96 GiB hardware identity
and a 24 GiB engine limit. The startup self-check passed. Python statement
and four-space whole-line edits passed including receipts. Two 27,796-token
TypeScript actions from zero hits also passed, omitting or preserving the
two-space indent as requested. These checks establish behavior only.

## Reproduce and inspect

The diagnostic modules live under `.build/thin`. Build the pinned private
reader first. Only building or executing the GPU checks requires Metal.
The archived receipts, histograms and cases can be graded on other hosts.

```sh
make perf-thin-lint
uv run --locked python scripts/check_thin_metal.py
uv run --locked python scripts/smoke_iq2_edits.py --profile iq2-cold-32k
```

For a fresh study use `scripts/build_thin_metal.py` with `trace`, `scatter`
or `tail`. Commit a new plan identifying the inputs and modules first.
Use the performance journal to preserve each attempted run. Switching the
current checkout to the commit recorded in the receipt also restores the
exact launcher and study configuration used for that run.
