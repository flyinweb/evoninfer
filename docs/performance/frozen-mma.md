# Frozen IQ1 Metal candidate

The [reference request](experiments/mac16-stable-mma/audit.json) took
42.3438 seconds for Agent and 41.4927 seconds for Code. Each is a single
observation from a running service. Neither time includes starting the server,
loading the model or running the independent primer. The first scored prompts
used 27,703 and 27,761 tokens in a 32,768-token window. The clock stops at
the end of the first complete tool proposal. An actual tool result and recall
must also pass. The 1,024-token increments grade longer structured responses.
Short actions have a [separate acceptance test](experiments/mac16-short-admission/review.json).

## What is frozen

Commit `51913e7c321cd640dfe51136c3677002499aa2b7` and the
[original receipt](experiments/mac16-stable-mma/attempts/20261219T182054Z-37c0412b/receipt.json)
identify the 1,024 and 2,048 row dispatch, the eight-head shader, the expert
IQ1 shard, the disk-backed n-gram table and the serial first-turn policy.
The later 2,048-only study is a different reader. Retain the original
[stock comparison](experiments/mac16-stable-mma/review.json). Agent JSON
whitespace changed against stock. The new comparison checks exact bytes and
token counts against the frozen candidate and reports stock parity independently.

The source machine has 96 GiB and a 38-core M2 Max GPU. The software selector
reports 16 GiB to an isolated service. A real 12 GiB memory guard is active.
This setup cannot establish pressure, SSD behavior or throughput on a physical
16 GB Mac. No other chip is enabled by the current dispatch guard.

## Rebuild the candidate locally

The build requires the pinned b13104 source archive and an existing stock
reader under `.build/reader`. These commands are for maintainers. The
candidate remains outside the signed app and the public model catalog.

1. Run `uv run --locked python scripts/build_frozen_mma.py`. The builder
   checks the measured shader and research patch before substituting the
   guarded host dispatch. It writes to a fresh directory. A missing pipeline
   or insufficient thread capacity selects the vector kernel and its original
   threadgroup geometry. Further compilation attempts stop in that worker.
   Only the first occurrence of a dispatch width or fallback is logged.
2. On a machine with the original verified IQ1 shard and the reviewed
   [expert refit](experiments/mac16-mixed-expert/recipe.json), run
   `uv run --with gguf==0.19.0 python scripts/build_frozen_pack.py BASE EXPERT OUTPUT`.
   Build dependencies can be staged before disconnecting. The output contains
   model data. Review redistribution rights before hosting it.
3. Import locally with `evoninfer.frozen_pack.install` using four paths in
   order, the stock first shard, stock second shard, delta and a **new**
   destination on the same APFS volume. The delta is 1,610,067,542 bytes.
   Reconstruction produces exactly 10,131,267,680 bytes. The second shard is
   a private copy-on-write clone. Original files remain available for rollback.
   The installer checks all inputs, constrains ranges and writes to staging.
   It flushes the result and publishes the pair only after the target hash
   matches. Damaged input, inadequate space or an interrupted write cannot
   activate a partial model. A hard kill may leave a private staging folder.
4. Regrade the local evidence with `make perf-frozen-mma-replay` and enforce
   it with `make perf-frozen-mma-lint`. The command rejects duplicate service
   IDs or ledgers. A fast result cannot offset a slower one. A failed attempt
   stays in the journal. A new release candidate needs its own reviewed plan.

## Promotion criteria

Require exact reproduction on both workloads, no more than 5% first-request
regression per workload, and over 30 output tokens/s on each long structured
increment. Report the original under-40-second challenge separately. The first
200 Multiple calls must yield at least 186 correct typed actions. All 30
independent negative requests must complete without a proposed action. A
blocked fragment or truncation still fails. No tool in this cohort executes.

Validate two independent guarded processes, the integrated tool policy,
actual lower-memory devices and the exact signed installer separately. Verify
the guarded worker's mapped shards, matrix dispatch and zero fallback. Do
not enable this path in setup based on the frozen binary alone. A source
result never substitutes for release qualification or a signed timing.
