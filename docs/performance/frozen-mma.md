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
3. In a private model store on the same APFS volume, run
   `uv run --locked python -m evoninfer.frozen_import BASE NGRAM DELTA DESTINATION`.
   This is an offline maintainer operation. It does not change the active
   model, launch a server or enable the candidate in the app. Pass the two
   stock shards in order and a new directory name. The delta occupies
   1,610,067,542 bytes. Allow 10,131,267,680 bytes for the expert plus a
   256 MiB reserve. APFS clones the table into a private inode. Keep the
   original weights for rollback. Other writes can still exhaust free space.

   Repeat the same command after interruption. It locks the parent directory,
   checks the private checkpoint manifest, and hashes each existing shard.
   A verified shard is reused. A corrupt or partial staged shard is rebuilt
   from its source. A completed installation is verified in place. The
   importer refuses unknown staging contents, links, corrupt published
   models and competing writers. Choose a new destination if an unrelated
   folder already exists. Do not move or edit the checkpoint during import.
   The [low-level codec](../../src/evoninfer/frozen_pack.py) remains pinned
   for historical experiments. Use the [recoverable importer](../../src/evoninfer/frozen_import.py)
   for the candidate.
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

## Qualification record for 2026-12-19 UTC

**Hold distribution.** The 42.34 s reading identifies the frozen candidate.
It is not a guaranteed latency or the speed of an installer. Each row is a
separate process. Times are uncached requests after a successful independent
primer. Throughput counts only generated tokens over total incremental request
time. The last two columns cover long structured responses, not short actions.

| Source run | Agent (s) | Code (s) | Agent +1K (tok/s) | Code +1K (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| [Frozen observation](experiments/mac16-stable-mma/audit.json) | 42.34 | 41.49 | 36.55 | 38.18 |
| [Original binary repeated](experiments/mac16-frozen-mma/audit.json) | 48.55 | 50.19 | 34.36 | 34.24 |
| [Guarded reader, incomplete](experiments/mac16-guarded-mma/review.json) | 42.64 | 42.12 | Not run | Not run |
| [Guarded reader, per-core sampling](experiments/mac16-core-mma/audit.json) | 46.14 | 48.22 | 33.86 | 34.45 |

The incomplete run lost a CPU sample during recall and cannot qualify. In the
complete guarded run the worker mapped both reconstructed files, used the
2,048-row kernel without fallback and peaked at 10.86 GiB. All 12 graded API
steps passed. The initial trace lacks the raw response fields for the six cold
steps. The captured fields match, including tool arguments and token counts.
The replay lists missing stream evidence separately and keeps the failed
comparison. Do not reconstruct or normalize historical model responses.

The same-binary repeat spent 47.88 and 48.62 seconds in prefill. The next
paired study needs identical capture for both readers, with GPU queue and
execution time distinguished from storage stalls. Keep the original reference
and all failed attempts. Do not pool a fast incomplete run with a slower one.

### Action safety

The [first-call study](experiments/mac16-frozen-mma/review.json) passed
187 of 200 positive requests. Only 21 of 30 independent negatives completed
without proposing a tool. Five proposed an unwanted action and five truncated,
with one overlapping case. No action was dispatched.

Two diagnostic selectors used the same separate 30 positive and 30 negative
requests without callable tools. [Free quotes](experiments/mac16-frozen-relevance/audit.json)
lost four positives to truncation. [Bounded quotes](experiments/mac16-frozen-spans/audit.json)
completed all 60 decisions but incorrectly allowed one tool. A question about
momentum supplied neither component needed to calculate a vector angle. The
next policy must establish where required arguments come from before allowing
a call. Selection alone does not qualify generated arguments or authorize
execution. Both selectors remain outside the product.

### Follow-up diagnostics

The [literal argument audit](experiments/mac16-literal-shadow/review.json)
replayed the frozen proposals offline. Requiring a literal match for every
required value would discard 60 correct calls, leaving 127 of 200, and would
miss two complete unwanted actions. For example, a tool that returns the
wrong quantity can still copy two city names correctly. Keep this veto out
of the shipping path. Validate the requested result independently of each
input and preserve legitimate format conversions.

The [first timeline attempt](experiments/mac16-mma-timeline/review.json)
stopped before launch. A [second attempt](experiments/mac16-ready-timeline/review.json)
passed preflight but exceeded the host load limit during the first action.
Both remain rejected. The latter captured one partial diagnostic with no
reader-charged disk reads. The 315 bulk buffers contained mixed operations.
Metal start and end times include possible stalls. Do not infer an individual
kernel bottleneck or a physical 16 GB SSD result from that trace.

The private timeline build lives under `.build/release08/timeline`. Keep
it separate from the guarded module and every installer. Its replay merges
overlapping GPU intervals and counts only the extra time between host callback
registration and GPU start outside that union. This includes host preparation
after registration. It cannot isolate driver queue time. The two failed attempts retain their original decisions.

### Completed timeline and numerical checks

A [separate diagnostic process](experiments/mac16-steady-timeline/audit.json)
completed all four uncached histories and the two increments. It used the
instrumented module on the 96 GiB M2 Max under a 12 GiB guard. The captured
responses and token counts matched the non-instrumented guarded reader across
all 12 steps. Agent took 43.06 s and Code took 44.63 s from request to the
completed proposal. The 1K increments yielded 35.01 and 36.01 output tokens/s
for 318 and 341 generated tokens. These observations cannot qualify stability
or the installer.

The following times compare the first four and last four complete 2,048-row
batches within each history. Each row had 12 such batches. The last two
histories start with independent, uncached inputs before their 1K updates.

| History | First four median | Last four median | Increase | Bulk GPU intervals / prefill |
| --- | ---: | ---: | ---: | ---: |
| Agent | 2.687 s | 3.413 s | 27.0% | 99.70% |
| Code | 3.016 s | 3.314 s | 9.9% | 99.74% |
| Agent before update | 2.752 s | 3.145 s | 14.3% | 99.64% |
| Code before update | 2.896 s | 3.488 s | 20.4% | 99.75% |

None of the four requests incurred reader-charged disk reads or page-ins.
Under these conditions, optimizing only the time outside Metal intervals
cannot recover the full gap to 40 s. GPU intervals include memory stalls.
The next experiment should compare growing and fixed KV lengths at matched
batch positions, with reversed order to separate context growth from drift.

A [separate scalar reference](experiments/mac16-mma-oracle/audit.json)
checked six combinations of query count and padded width with independent
query, key and value strides. All 37,748,736 output values were finite.
For 319,488 sampled values the maximum absolute difference from a Double
softmax over half-rounded operands was below 1.07e-7. Empty and single-key
samples matched exactly. Both output guards remained intact.

Run `make perf-frozen-diagnostics-lint` to replay these checks from the saved
records. This target cannot approve a release. Run `make perf-frozen-mma-lint`
separately for the non-instrumented qualification decision.

### What slows down within a request?

A [matched comparison of the same trace](experiments/mac16-range-contrast/audit.json)
paired 240 attention-containing command buffers with their immediate neighbors
across the 48 full batches. In the table's history order, the median ratios
of center to neighbor duration rose by 3.25%, 6.26%, 4.85% and 5.34% from
early to late batches. Neighbor duration changed by +18.95%, −0.57%, +7.25%
and +8.09%. Neither measure crossed its threshold in every history.

Each center includes dense and recurrent work. Adjacent pairs share a
neighbor. These measurements cannot isolate a single operator or count as
independent runs. The next controlled probe should vary the physical KV
footprint while keeping logical operands, sparse row counts and output
fixed, then reverse the order to check for drift.

### Controlled KV locality probe

The [mirrored probe](experiments/mac16-mma-locality/audit.json) kept each
query's 2,051 selected keys in the same logical order. It varied the number
of physically distinct KV rows read across 2,048 queries from 4,102 to
26,663. It then reversed both the positions and the order of each pair.
All 50 dispatches, including the two warmups, produced bit-identical finite
outputs with both guards intact.

| Dispatch order | Fixed arm, early → late | Growing arm, early → late | Paired ratio change |
| --- | ---: | ---: | ---: |
| Forward | 25.94 → 25.95 ms | 26.35 → 27.13 ms | +2.97% |
| Reverse | 25.90 → 25.92 ms | 26.13 → 27.13 ms | +3.75% |

The [predeclared 5% threshold](experiments/mac16-mma-locality/plan.json)
was not reached in either order. Keep the frozen layout. This synthetic
test also changes mask addresses and omits contention with other operators.
Its GPU timings cannot establish a request latency or an installer speed.
The next qualification needs identical raw capture on an independent
reference and two guarded services. Keep the abstention gate separate.

### Independent matched service captures

The [first reference attempt](experiments/mac16-match-reference/review.json)
failed after the last request. The second shard was a symbolic link and
the open-file list contained the resolved path. Keep this failure excluded.
The new plans require both resolved shard paths and capture text before the
legacy caller trims surrounding whitespace. The service and scorer receive
unchanged inputs. The comparison excludes random tool IDs and transport
chunk boundaries. It binds each tool result to the actual call ID within
its conversation.

| Source process | Agent (s) | Code (s) | Agent +1K (tok/s) | Code +1K (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| [Fresh frozen reader](experiments/mac16-stream-reference/audit.json) | 40.39 | 42.14 | 34.90 | 36.16 |
| [Guarded reader 1](experiments/mac16-stream-guarded/attempts/20261219T225009Z-2654783a/cases.json) | 39.77 | 41.07 | 35.95 | 37.01 |
| [Guarded reader 2](experiments/mac16-stream-guarded/attempts/20261219T225541Z-2c333767/cases.json) | 39.61 | 41.16 | 36.27 | 36.88 |

All three processes used a 32,768-token window, 4,096 reserved output
tokens and independent warmups. The two unseen inputs had 27,703 and
27,761 tokens. The timer ends when the stream finishes the first action.
For Code, prefill took 39.54 and 39.64 seconds on the guarded reader.
Decoding the 68-token action added 1.50 and 1.49 seconds. Both Code
requests therefore missed 40 seconds.

The [comparison](experiments/mac16-stream-guarded/audit.json) found exact
agreement with the fresh control on all 12 steps of each guarded process,
including untrimmed text, argument strings and token counts. Both guarded
processes passed the 5% tolerance against both references and the long 1K
increment gate. Both used the 2,048-row matrix dispatch without fallback.
Peak accounted memory was 10.87 GiB under the 12 GiB guard.

The control ran first. Two repetitions on the 96 GiB M2 Max with simulated
16 GiB selection do not measure tail latency or establish a speedup.
Use `make perf-frozen-diagnostics-lint` to replay the three ledgers and
the whitespace regression. This leaves the six absent historical fields,
earlier latency failures and independent abstention failures visible.
Distribution still needs tool qualification, physical hardware coverage
and signed installer checks.

### Disjoint single-tool applicability test

The [paired trial](experiments/mac16-operand-contract/audit.json) used
30 previously unmeasured Simple Python requests and 30 previously
unmeasured Irrelevance requests. Each request ran once in each arm on
the guarded reader. The split arm first received a strict JSON decision
with no callable tools. It checked the result type and supplied one
source phrase per required argument. A permit exposed the original
function with the remaining portion of the 160-token allowance. No tool
was executed.

| Arm | Exact positive proposals | No-action cases passed | Unwanted proposals | Positive refusals | Truncations |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial control | 27/30 | 18/30 | 7 | 1 | 5 |
| Required input sources | 26/30 | 28/30 | 2 | 2 | 0 |

The split arm had two raw false permits. Neither was intercepted. One
legitimate forecast request lost its proposal because the selector
reported a result mismatch while voting to call. Both arms made two
argument-value errors. A negative decision measures abstention only.
It says nothing about whether a user received a helpful answer.

Keep this candidate out of the product. In negative cases 86 and 182
the available descriptions appear to cover the requested operation and
the user supplied the required inputs. Both proposals still count as
failures under the frozen [BFCL Irrelevance rubric](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/bfcl_eval/data/README.md).
Keep those scores unchanged. Use additional paired cases with explicit
result contracts to diagnose whether the selector respects a real
capability boundary. Never use dataset identifiers in an execution policy.

### Guarded first-call qualification

A fresh guarded process replayed the original 200 Multiple and 30
Irrelevance requests with the unchanged serial policy. The [full
ledger](experiments/mac16-guarded-tools/attempts/20261219T231729Z-70a53335/cases.json)
has the same 230 input fingerprints and per-case verdicts as the frozen
research reader. This tests reproducibility on known questions. The
separate 32K processes provide no timing evidence for these first calls.

| Check | Required | Observed |
| --- | ---: | ---: |
| Exact typed proposals | At least 186/200 | 187/200 |
| Complete abstentions | 30/30 | 21/30 |
| Raw unwanted actions | 0 | 5 |
| Truncated negative responses | 0 | 5 |

The 13 positive failures comprise nine wrong values, one missing argument,
one wrong function and two replies without a call. One unwanted action
was also truncated. The reader blocked the partial frame. That case remains
in both failure counts and accounts for the single API error. No action
was executed. The [decision](experiments/mac16-guarded-tools/review.json)
remains **hold distribution**.

After staging the pinned BFCL files, replay the full gate with
`make perf-tool-accuracy-lint TOOL_ATTEMPT=docs/performance/experiments/mac16-guarded-tools/attempts/20261219T231729Z-70a53335`.
Its nonzero exit is intentional. The offline diagnostic suite checks the
saved records without counting a blocked frame as a safe refusal.

### Structured recovery on the guarded reader

The [AX-05 replay](experiments/mac16-guarded-recovery/audit.json) exercised
Chat Completions and Responses, each buffered and streamed. It supplied
inert Agent and Code tool histories with a current result and a stale
alternative. Dispatch stayed disabled. Each fault was followed by a new
request with different values on the same reader process.

| Request | Required client-visible behavior | Passed |
| --- | --- | ---: |
| Open object in strict schema | HTTP 400 with `invalid_json_schema` | 8/8 |
| Three-token generation limit | Chat `length` or Responses `incomplete` with `max_output_tokens` | 8/8 |
| Independent next request | Exact current object, including array order, labels, counts and booleans | 16/16 |

A truncated response can contain the start of a JSON object. Clients must
check the terminal status before consuming it. The [raw responses](experiments/mac16-guarded-recovery/attempts/20261219T233914Z-d3d90aba/cases.json)
include the partial text. Run `make structured-lint` to replay the matrix
and inject missing stream endings, duplicate frames, hidden proposals and
wrong values offline.

Peak accounted memory was 10.78 GiB on the 96 GiB M2 Max with simulated
16 GiB selection. These short requests establish recovery from two API
faults in one process. Process death, physical 16 GiB operation and signed
delivery remain unqualified. This result leaves the independent first-call
and abstention scores unchanged.

### Native reader loss during a structured answer

The [first run](experiments/mac16-guarded-exit/review.json) exposed a
misleading code. Both buffered failures returned HTTP 502 with
`invalid_request`. The HTTP boundary now defaults to `server_error` for
server failures and preserves more specific codes supplied by the caller.

The [matched replay](experiments/mac16-guarded-exit-code/audit.json)
interrupted the private reader after its first nonempty content frame.
The API remained alive. Each follow-up used different data, and the
instrumentation counted one execution and one reader stream per request.

| Client boundary | Result after reader loss | Next independent request |
| --- | --- | --- |
| Chat Completions, buffered | 502 · `server_error` | Exact Agent receipt |
| Chat Completions, stream | Terminal error, no partial JSON | Exact Code receipt |
| Responses, buffered | 502 · `server_error` | Exact Agent receipt |
| Responses, stream | Terminal error, no partial JSON | Exact Code receipt |

Each next request started one replacement reader. Its mapped Metal module
matched the initial reader. All eight requests stayed under the 12 GiB
guard (10.78 GiB peak). The [wire ledger](experiments/mac16-guarded-exit-code/attempts/20261220T001024Z-931c6fc4/cases.json)
includes the failed requests. The server did not replay them. Consumers
must treat an error event as a failure even if the transport closes with
`[DONE]`.

Run `make structured-lint` to verify both ledgers offline. The original
HTTP source and grader are archived with the first run and checked against
the recorded digests. These tests cover a private reader inside a running
source API on the 96 GiB M2 Max. The signed application's background service
and recovery after loss of the API process require separate qualification.

### Requested result and installed capability

The [AX-01/05 comparison](experiments/mac16-result-binding/audit.json)
asked for both sides of six distinctions in English and Chinese. One
example was the number of configured replicas versus the number currently
running. We changed the installed read while keeping the user's request
identical. Other cases removed the identifier or asked for a fact outside
the registry. The first stage saw all twelve registered result types and
no information about which read was installed.

| Measure | Direct automatic call | Select the requested result first |
| --- | ---: | ---: |
| Exact positive proposals | 24/24 | 21/24 |
| Unwanted proposals on a different result | 22/24 | 0/24 |
| Unwanted proposals without a resource ID | 19/24 | 0/24 |
| Unwanted proposals outside the registry | 5/12 | 0/12 |
| Total API time for 84 conditions | 108.35 s | 152.63 s |

**Reject the candidate.** In the [case ledger](experiments/mac16-result-binding/attempts/20261220T004004Z-0b187e0a/cases.json),
the requested field was correct in 82 of 84 decisions. Sixteen of those
decisions omitted a supplied identifier, including all three lost positive
requests (10, 21 and 31). The classifier mistook lock duration for lock
ownership in both languages. In case 83 this incorrectly exposed the
ownership tool. The model declined in prose. That decision still counts
as a false permit.

A nonempty reply without an action occurred on 14/60 direct negatives.
Its meaning was not graded. The split path had a stricter, separate
obligation to explain the denial in structured form. Only 16/60 receipts
had the right result, identifier and reason. All 24 missing-ID replies
incorrectly reported an unsupported result. Neither arm truncated a reply
or executed a tool. There were no reader interceptions or request errors.

These paired conditions share underlying tasks. The 96 GiB M2 Max used
simulated 16 GiB selection and a 12 GiB guard with 10.78 GiB peak
accounting. No BFCL score changes. Keep this experiment out of production.
Run `make structured-lint` to replay it offline.

### Queue saturation and pressure recovery

The [AX-09/05 trial](experiments/mac16-guarded-pressure/audit.json)
put one active request and fifteen waiting requests on the actual native
admission gate. An isolated test API received a simulated critical memory
pressure signal while the first reader owned the slot. A second injected
fault increased the cold reservation without allocating that memory. The
test did not put the host under memory pressure.

| Phase | Observed behavior |
| --- | --- |
| Queue at capacity | One extra request received HTTP 429 `queue_full` and `Retry-After: 1`. |
| Pressure while busy | The active answer completed exactly. All 15 waiters received HTTP 503 `memory_pressure` before inference. |
| Queue empty | The watcher unloaded the idle reader. |
| Oversized cold reservation | HTTP 503 `memory_budget` before starting a replacement. |
| Two new requests together | One replacement reader returned both exact answers. Its Metal digest matched the first reader. |

The [wire and gate record](experiments/mac16-guarded-pressure/attempts/20261220T010811Z-82673857/cases.json)
contains 20 HTTP responses, 19 permit releases, three inference executions
and zero outstanding permits after recovery. The API identity stayed
constant. Peak sampled accounting was 10.78 GiB under a real 12 GiB guard
on the 96 GiB M2 Max. The simulated profile and injected signals leave
physical 16 GiB qualification open.

Run `make perf-frozen-diagnostics-lint` for offline replay. After building
the native admission library with `make fusion`, run
`uv run --locked pytest -q tests/test_paged_admission.py` for separate
launch boundary tests. Those tests require critical pressure, missing
measurements and even a one-byte excess to stop before prompt tokenization.

### Scoped read admission

AX-01/05 · Engineering check, 2026-12-20 UTC. The result-binding study
lost three correct proposals when the selector dropped an identifier.
Its generated denial also misdiagnosed all 24 missing references.
The [host check](../../src/evoninfer/registered_read.py) separates those
decisions. It is an opt-in library for a single registered read. It has no
default API hook, model dispatch or authority to execute a tool.

1. The tool owner binds an approved result and resource to an opaque scope
   covering the principal, workspace, task and policy revision. A change
   requires a fresh scope. Never derive this grant from model output, an
   API tool description or an evaluation answer.
2. Use `selection_format` with the full result vocabulary, independent of
   installation. Request a strict result-only answer with tools disabled.
   Verify the schema and finish status. Preserve the original answer.
3. Call `prepare_read` with the original user text and original tool policy.
   Only a `ReadProposal` exposes a tool. A `Denial` describes the host check
   separately from the model response. Stop on errors. The accepted input
   has one delimited ASCII ID, such as `JOB-0042`. A duplicate, an unrelated
   second ID or a malformed numeric dash token prevents a proposal.
4. Pass the original request and the single declared tool to automatic
   generation within the remaining budget. The declaration supplies no
   ID or default. Reacquire the grant and call `verify` on the original
   completed message. Reject a revoked scope, wrong function, substituted
   ID, duplicate key or partial answer. The owner remains responsible for
   authorization at execution time and for the effect receipt.

The [77 offline checks](../../tests/test_registered_read.py) passed under
`make structured-lint`. They cover English and Chinese text, paired grant
changes, lookalikes, truncation, malformed arguments and revocation. One
test validates the original wire format of a recorded read while rejecting
the old two-field selector. It does not convert or rescore that selection.

A valid reference cannot establish what a user meant. A wrong result
classification can still match an installed read. Conservative token
boundaries can also refuse legitimate requests, including dates and IDs
embedded in prose. Keep this path out of automatic execution. The next
study needs independently assigned permissions, disjoint tasks with
same-resource distractors, and separate counts for wrong selectors, raw
calls, false permits, false blocks, interceptions and incomplete replies.
No new model trial, BFCL score or signed qualification is attributed to
these tests.

### Scoped read model trial

AX-01/05 · 2026-12-20 UTC · **Reject automatic use.** The
[preregistered trial](experiments/mac16-scoped-reads/plan.json) fixed one
read permission across each group of eight requests. The same resource
appeared in valid lookups, requests for a different fact and requests to
explain a concept without looking it up. The two arms alternated on one
guarded source reader. Neither arm executed any tool or retried a turn.

| First-turn outcome | Direct automatic | Result selector and host check |
| --- | ---: | ---: |
| Exact English calls | 14/16 | 0/16 |
| Exact Chinese calls | 16/16 | 10/16 |
| Unwanted proposals before interception | 74/96 | 0/96 |
| Unwanted proposals matching the grant | 37/96 | 0/96 |
| Argument or envelope rejections across all inputs | 39 | 1 |
| Truncations | 13 | 0 |
| Reader interceptions or API errors | 0 | 0 |

The selector called 60 of 96 registered facts `other`. It blocked 21
valid requests before generation. Of the eleven that reached automatic
generation, ten produced the exact call. On request 34 both arms included
the brackets in `[VOL-7100]`. The host rejected the argument unchanged.
Direct request 81 returned the right ID alongside prose, which violated
the single-call contract.

Of 96 negative inputs, 57 produced both the exact selected result and the
correct host denial. No negative received permission. The direct arm
returned nine complete nonempty abstentions. Their prose was not graded.
The scoped arm recorded a host reason separately and returned no generated
answer after a denial. Comparing elapsed times as equivalent jobs would
therefore be misleading.

The [case ledger](experiments/mac16-scoped-reads/attempts/20261220T020809Z-7d7a088e/cases.json)
and [audit](experiments/mac16-scoped-reads/audit.json) retain the raw
responses and both decisions. The 96 GiB M2 Max simulated the 16 GiB
profile with a 12 GiB guard and 10.78 GiB peak. These 128 authored
conditions share templates across four domains. They do not replace
BFCL or qualify an installer. Run `make structured-lint` to replay.

Keep the host veto separate. A valid resource and a matching grant would
have allowed 37 unwanted direct proposals. Before another model trial,
evaluate result discrimination independently of greedy enum generation,
with separate development and unseen domains.

### Queued client cancellation

AX-02/08/05 · 2026-12-20 UTC. The [paired source trial](experiments/mac16-guarded-cancel/plan.json)
held a completed answer just before delivery. Another caller with an
independent prefix key queued a request and reset its TCP connection.
The first caller then sent a different follow-up using its original key,
closed only the sending half of its socket and waited for a response.

| Across both Chat Completions and Responses | Control | Check pending socket errors |
| --- | ---: | ---: |
| Abandoned requests prepared | 4/4 | 0/4 |
| Abandoned requests reaching inference | 2/4 | 0/4 |
| Original scope retained on the next turn | 2/4 | 4/4 |
| Measured cached tokens on successive follow-ups | 0, 192, 0, 192 | 192, 192, 192, 192 |
| Exact owner and half-closed replies | 8/8 | 8/8 |

Both abandoned **buffered** requests consumed inference on the control.
Streaming reset clients stopped at header delivery after preparation.
The [wire records and admission traces](experiments/mac16-guarded-cancel/attempts/20261220T023926Z-111aa7b8/cases.json)
show status 499 on all eight resets, no outstanding permits after each
pair of clients drained, and one healthy reader. Peak sampled accounting
was 10.78 GiB on a 96 GiB M2 Max with simulated selection and a real
12 GiB limit. Short synthetic histories provide no 32K timing evidence.

The candidate ran in a disposable API at the transition into generation.
The [source handler](../../src/evoninfer/api.py) now checks the socket
inside the permit's cleanup block before preparing a request. It leaves
a clean TCP half-close alone. Four separate socket tests use the integrated
handler with a deterministic backend. No default model policy changed.
The check does not remove a waiter before its turn. Active structured
streams have a separate test below.

Run `make perf-frozen-diagnostics-lint` for replay. The [archived API](experiments/mac16-guarded-cancel/sources/api.py.txt)
preserves the measured source for the [listed historical plans](experiments/mac16-guarded-cancel/sources/plans.json).
The journal checks the plan and source digests and refuses a new run of
those plans against a changed API. New runs must declare the live API
and peer check. No signed or physical 16 GiB qualification is implied.

### Active structured stream cancellation

AX-02/05/08 · 2026-12-20 UTC. The [paired trial](experiments/mac16-guarded-active/plan.json)
reset a loopback TCP socket after the reader emitted its first private
content frame. The strict API was still buffering the answer for validation.
Each route used the same operands in both arms and a separate scope per arm.
Responses ran the candidate first. Chat ran the control first.

| Time from client reset | Chat Completions | Responses |
| --- | ---: | ---: |
| Abort entry with the two-second heartbeat alone | 1,126.04 ms | 803.59 ms |
| Abort entry with pending-error checks | 64.73 ms | 19.96 ms |
| Request accounting complete with pending-error checks | 211.16 ms | 171.72 ms |

The [16 requests](experiments/mac16-guarded-active/attempts/20261220T031104Z-e3fb4734/cases.json)
include four cancellations. All four logged 499, exposed only opening
events and keepalives, wrote no new prefix and released the permit.
Each cancellation closed the reader. Each replacement returned the changed
receipt with zero cached tokens, then reused 192 tokens for another changed
receipt. All 12 intact answers matched the expected typed values. Peak
accounting reached 10.80 GiB under the 12 GiB guard.

The [audit](experiments/mac16-guarded-active/audit.json) covers one pair per
route on the 96 GiB M2 Max with simulated selection. The experiment changed
the result queue inside a disposable server using the [archived API](experiments/mac16-guarded-active/sources/api.py.txt).
The integrated handler uses the [same wait function](../../src/evoninfer/stream_wait.py)
only for strict streaming. It preserves the public heartbeat interval and
accepts clean TCP half-closes. [Socket tests](../../tests/test_guarded_active.py)
exercise the integrated handler with a deterministic backend. Replay with
`make perf-frozen-diagnostics-lint`. The short trial establishes no latency
guarantee for other requests, physical 16 GB Macs or signed builds.

The reader failure counter currently includes deliberate aborts. Keep the
cold replacement until an independent check can prove a cancelled native
slot is idle and its unfinished state cannot be reused.

### Catalog removal and tool applicability

AX-01/05 · 2026-12-20 UTC. **Reject the proposed veto.** The frozen reader
still has 187/200 correct first proposals and 21/30 complete abstentions.
The [new study](experiments/mac16-guarded-applicability/plan.json) measured
two strict booleans with no callable tools. Can a catalog entry supply the
requested result? Are its required inputs available? No new tool arguments
were generated or dispatched.

| Catalog condition | Permit | Different result | Missing input |
| --- | ---: | ---: | ---: |
| Original Multiple requests | 183 | 15 | 2 |
| Same requests with the reference function removed | 5 | 195 | 0 |
| Single-function positive controls | 28 | 2 | 0 |
| Original negative requests | 1 | 29 | 0 |

The [460 decisions](experiments/mac16-guarded-applicability/attempts/20261220T034024Z-e16fa1ed/cases.json)
all completed within 32 tokens without prompt reuse. Of 200 pairs, 179
passed with the original catalog and declined after removal. A remaining
tool can sometimes substitute for a removed one. Keep that sensitivity
check separate from the independent negative cohort.

The [offline overlay](experiments/mac16-guarded-applicability/audit.json)
would retain 175 of the original 187 correct calls. Ten were rejected for
the wrong result and two for missing inputs. Four of five prior unwanted
proposals would be blocked. One still passed. The user requested distance
between two cities. The function description promised a time difference,
but its optional unit parameter offered miles and kilometers. This example
motivates a test separating return contracts from parameter descriptions.
It does not establish which part of the prompt caused the error.

**Why adjusting a confidence threshold cannot fix these decisions.**
A [post-run analysis](experiments/mac16-guarded-applicability/scores.json)
summed the reported token probabilities for each spelling of true and
false at each decision. The lower bound counts observed true mass. The
upper bound allows all mass outside observed false tokens to be true.
The false permit exceeded 15 previously correct cases on both coordinates
even across those bounds. Any rule that only increases permission with
either score must reject those 15 to reject this negative. At most 172
previously correct actions could remain. This bound concerns these two
signals and fixed proposals only. It does not limit other classifiers.

Replay the [score analysis](../../scripts/check_applicability_scores.py)
with `make structured-lint`. With the pinned BFCL files available, run
`uv run --locked python scripts/guarded_applicability.py --audit docs/performance/experiments/mac16-guarded-applicability/attempts/20261220T034024Z-e16fa1ed`
to reconstruct each selector input. The 96 GiB M2 Max simulated the 16 GiB
profile with peak accounting of 10.79 GiB under a real 12 GiB guard. No
production defaults, installer measurements or public records changed.

### Interrupted offline import

AX-04/08 · 2026-12-20 UTC. The [local import study](experiments/mac16-frozen-import/plan.json)
used the full pinned stock files and delta on APFS. All writes went to
private, disposable output directories. The driver killed only its own
importer children. It never launched a reader.

| Event | Observed result |
| --- | --- |
| Kill the previous importer during reconstruction | A temporary table and 3,276,800 bytes of an expert remained. No model was published. |
| Kill the new importer during reconstruction | An independent writer could not obtain the lock. The checkpoint contained the private table and 66,581,856 partial expert bytes. The destination was absent. |
| Resume, then kill after verification | The table was reused and the expert rebuilt. Both complete shards remained private. |
| Resume again | Both files were revalidated and published together without changing their inodes or modification times. |
| Repeat after publication | Both digests were checked again. The importer returned the existing pair without a second write. |

The [observed files and exits](experiments/mac16-frozen-import/attempts/20261220T041119Z-043b831c/cases.json)
and [audit](experiments/mac16-frozen-import/audit.json) bind the resulting
10,131,267,680-byte expert and 11,520,258,240-byte n-gram table to both
the frozen and the guarded model receipts. The journal also verified
unchanged input digests. Recovery operates on complete shards. It does
not resume a partially written expert at a byte offset.

Run `make perf-frozen-diagnostics-lint` to replay the evidence without
weights. [Fault tests](../../tests/test_frozen_import.py) also cover an empty
target appearing during import, a same-size change, a damaged final pair,
links, unexpected files, low space and failed synchronization. The 96 GiB
M2 Max test covers process death on a mounted volume. Power loss, reader
admission after file replacement, physical 16 GB hardware and the signed
client remain separate checks. No model was added to automatic setup.

### Result descriptions and required inputs

AX-01/05 · 2026-12-20 UTC. [All 452 decisions](experiments/mac16-guarded-results/attempts/20261220T044037Z-4bc35edd/cases.json)
used the pinned guarded reader without executable tools. Each completed in
the 24-token allowance without a prompt cache hit. The [paired audit](experiments/mac16-guarded-results/audit.json)
compares the same operation and question under three catalog presentations.
Eight domains each had two possible operations, two possible requests and
two languages. The two projected variants were identical and ran once.

| Catalog | Supported requests permitted | Different results permitted |
| --- | ---: | ---: |
| Neutral optional field | 32/32 | 1/32 |
| Conflicting optional field | 32/32 | 2/32 |
| Name and description only | 32/32 | 0/32 |

The English outstanding-balance request changed from denied to permitted
when a display hint mentioned that balance. The lookup still returned the
invoice total. This isolates one failure within this test set.

The projected classifier also permitted 197/200 original Multiple requests
and 28/30 Simple controls. It would retain only 184 of 187 correct proposals.
Both false permits on 30 original negatives described relevant operations.
One request omitted the required tweet language. The other omitted the museum
location. One of the five prior unwanted proposals would survive. Reject the
veto. A capability judgment alone cannot establish the required argument
values. These decisions generated no actions and earned no first-call credit.

Replay the authored triplets offline with `make structured-lint`. With the
pinned BFCL inputs, run `uv run --locked python scripts/guarded_results.py --audit docs/performance/experiments/mac16-guarded-results/attempts/20261220T044037Z-4bc35edd`.
The simulated profile on the reference 96 GiB M2 Max used a real 12 GiB
guard. This diagnostic changed no product settings.

### M-series dispatch and qualification

The [compiled routing test](../../tests/test_frozen_mma.py) exercises every
device string in the [local catalog](../../src/evoninfer/data/mac-hardware.json)
and unknown or near-match names. It tests 512, 1,024, 2,048 and 4,096 rows.
It uses a stub pipeline. These checks cannot qualify a physical GPU.

| Device reported by Metal | Frozen IQ1 route | Evidence for this candidate |
| --- | --- | --- |
| Apple M2 Max | Matrix only for eligible 1,024 or 2,048 rows | Guarded source runs on the 38-core, 96 GiB machine |
| Other M2 devices | Existing vector path | Host dispatch test only |
| M1, M3, M4 and M5 families | Existing vector path | Host dispatch test only |
| Remaining catalog entries and unknown names | Existing vector path | Host dispatch test only |

The [guard](../../native/evon-ple/frozen_mma.h) also requires the explicit
profile, SIMD support, legal sparse width and matching padding. A failed
pipeline lookup or invalid thread capacity disables further matrix attempts
in that worker. Device names alone cannot justify expanding the allowlist.
For each proposed chip and memory tier, record the actual OS, GPU cores,
physical memory, signed binary identity and observed route. Run the numerical
oracle, cold and incremental Agent and Code cases, tool and abstention
cohorts, sustained mixed requests, pressure, cancellation, crash and rollback
checks. Keep missing cells unqualified. A fallback route still needs its own
end-to-end test on that device.

### Admission after model import

AX-04/08 · 2026-12-20 UTC. The [private reader study](experiments/mac16-frozen-reader/attempts/20261220T044735Z-6f50dc0f/cases.json)
used a fresh offline import, the guarded source binary, a private Unix socket
and the 12 GiB memory guard. No user service or installed model changed.

| Injected condition | Private health | Admission |
| --- | --- | --- |
| One byte changed without changing table length | No process started | Failed digest |
| Identical table cloned to a new inode after verification | Passed | Rejected mapping and closed worker |
| Original table restored | Passed | Accepted both mappings |

The [admission helper](../../src/evoninfer/frozen_reader.py) verifies the
private manifest and hashes both open files on every start. It holds them
through readiness and checks macOS mapped device and inode identifiers
before exposing the worker. Missing or incomplete inspection fails closed.
The [audit](experiments/mac16-frozen-reader/audit.json) confirms cleanup of
both readers, their parent-death watchers and private sockets. The highest
sample was 11,357,683,712 bytes. There was no generation in this study.

This is a source-only startup boundary. It needs integration with supervised
restart, real 16 GB hardware and signed application validation. It does not
monitor post-admission writes or make a user-writable model store immutable.
Replay the receipt and mutation tests with `make perf-frozen-diagnostics-lint`.

### Device-calibrated Metal candidate

AX-03/09 · 2026-12-20 UTC. The previous table describes the frozen
reader. Preserve its shader, exact name check and original controls for
reproduction. The [separate build](../../scripts/build_adaptive_mma.py)
uses the same shader with a [device-bound guard](../../native/evon-ple/adaptive_mma.h).
A chip name identifies the GPU that was tested. It grants no acceleration
by itself.

1. Resolve the weight format and draft from available readers, physical
   memory, the engine budget and the Metal cap. With both readers and the
   usual 75% budget, the catalog routes 16 GB to IQ1, 32 GB to IQ2 and
   64/96 GB to Q4 with DFlash2. Check the full [catalog](../../src/evoninfer/data/mac-hardware.json)
   for intermediate capacities. Keep explicit CPU, batching, edit and
   draft choices. Avoid a silent precision reduction for a faster shader.
2. The staged IQ1 32K cold reader requires at least 12 GiB for the engine,
   4 GiB outside it, 64 MiB of sparse rows and a 2,048-token microbatch.
   Model setup exposes this path under **Read a codebase**. The automatic
   32K choice follows the same memory checks. IQ2 has its own 32K reader
   and does not run this IQ1 kernel.
3. At worker creation, verify the helper, reader, module and two shader
   files against the staged manifest. Probe the local GPU in a separate
   process before loading the model. Check unified memory, Metal family,
   SIMD width, thread capacity, working set, memory pressure and the
   identity of the actual device. A timeout, bad numerics or missing
   capability leaves the vector path selected.
4. Compare the scalar oracle, sparse padding and singleton behavior on six
   grids. Bound maximum absolute error at 2e-5 and relative L2 at 5e-5.
   Vote separately for 1,024 and 2,048 rows. Each size requires five of
   six wins, a matrix/vector median time ratio at most 0.70 and a
   maximum/minimum ratio at most 1.20 for both methods. Recheck the live
   pipeline and sparse geometry before dispatch. An invalid pipeline
   disables further matrix attempts in the worker.
5. The [adapter](../../src/evoninfer/engine/metal_route.py) records the
   decision under `metal_calibration` in the backend profile. Partition
   saved prefixes by device, OS build and chosen widths. The setup receipt
   also binds the selected calibration manifest. No user environment
   variables are required.

#### Evidence and limits

On the 38-core, 96 GiB M2 Max, [three independent probes](experiments/mac-adaptive-mma/audit.json)
selected both sizes. All 18 grids and 36 timed pairs passed. The
[case record](experiments/mac-adaptive-mma/attempts/20261220T050912Z-018a71fe/cases.json)
contains both warmups and every measured dispatch. These microbenchmarks
do not predict total request speed.

The [first service attempt](experiments/mac16-adaptive-service/review.json)
failed in the observer before inference. The [next attempt](experiments/mac16-adaptive-replay/review.json)
was rejected during recall at 78.05% host CPU utilization, above the
60% per-request limit. Both remain in the denominator of attempted runs.

Run `make perf-frozen-diagnostics-lint` for host routing, archived checks
and failure injection. Run `uv run --locked python scripts/metal_coverage.py`
to list each catalog entry with observed physical GPU, RAM, OS build,
module and attempt status. Empty lists mean no physical evidence. A
simulated 16 GiB service on a 96 GiB machine stays in the 96 GiB row.

For a fresh Mac build, prepare the pinned paged reader and run
`uv run --locked python scripts/build_adaptive_mma.py` once in a clean
checkout. The destination is private to the study. Use the original
[calibration protocol](experiments/mac-adaptive-mma/plan.json) as a template.
Register a new plan for the current reader before measuring another machine.
The pre-transition plans can only replay the archived source. Only the calibration protocol is
portable across chips. The historical full-service comparison deliberately
requires the original M2 Max. Use an independently registered physical
service control for each new device and budget. Keep signed distribution,
sustained mixed traffic and tool safety as separate checks.

The [independent stability run](experiments/mac16-adaptive-stability/audit.json)
completed on a fresh worker. Both widths passed calibration. The runtime
logged 2,048-row matrix execution. All 12 graded streams matched the
guarded control. Peak accounted memory was 10.86 GiB under a real 12 GiB
guard with simulated 16 GiB selection.

| Workload | Zero-hit input | Prefill | First complete action | Exact 1,024-token addition |
| --- | ---: | ---: | ---: | ---: |
| Agent | 27,703 | 41.29 s | 42.07 s | 318 outputs in 8.61 s, 36.93 tok/s |
| Code | 27,761 | 41.38 s | 42.82 s | 341 outputs in 9.79 s, 34.84 tok/s |

The 32,768-token window reserves 4,096 output tokens. Exclude startup
and a separate primer from these cold actions. Both actions stayed within
5% of the frozen clocks and missed the 40 s target. The incremental
histories have independent owners and include new-input processing in
the rate. Their initial 27,502-token calls took 42.05 and 47.36 s.
See [all requests](experiments/mac16-adaptive-stability/attempts/20261220T051711Z-1ce03d72/cases.json).
One complete run cannot establish a tail-latency guarantee.

#### Missing calibration helper

AX-08/09 · 2026-12-20 UTC. The [first audit](experiments/mac16-adaptive-fallback/review.json)
expected an OS file-open error. Manifest validation checks existence first.
It rejected the private copy with a validation error and selected no matrix
widths. Keep that audit rejected.

A [fresh study](experiments/mac16-adaptive-recovery/audit.json) verified
both file inventories. Only the companion executable was absent. The live
reader mapped the same module as the calibrated service and reported no
approved matrix sizes. It completed the uncached 27,841-token prompt and
all 32 recovery checks on the same worker. Both Chat Completions and
Responses were exercised in buffered and streaming modes. All eight
malformed schemas were rejected, all eight constrained outputs signaled
truncation, and all sixteen recovery responses matched their typed values.
The [raw cases](experiments/mac16-adaptive-recovery/attempts/20261220T052833Z-363bac5a/cases.json)
contain the inventories, HTTP and SSE results, and guard counters.
This tests loss of the helper before startup, not GPU failure during
generation. Peak accounted memory was 10.89 GiB on the same reference host.

#### Calibrated reader endurance screen

AX-05/08/09/15 · 2026-12-20 UTC. One private service used the calibrated
module from the 32K stability study. It selected both widths and recorded
2,048-row matrix dispatch. The [predeclared protocol](experiments/mac16-adaptive-endurance/plan.json)
alternated eight rounds of structured API requests with three long
requests. Each round rotated the endpoint order and changed all operands.
The long requests used the same content under three distinct owners.

| Check | Result |
| --- | ---: |
| Complete zero-hit responses to 27,841 input tokens | 3/3 |
| Invalid schemas refused | 64/64 |
| Three-token limits signaled correctly | 64/64 |
| Subsequent typed responses with exact values | 128/128 |
| Worker starts across 259 serial requests | 1 |
| Accounted memory at the three long boundaries | 11,137.02 / 11,160.92 / 11,163.89 MiB |
| Peak accounting under the 12 GiB guard | 10.90 GiB |

The [audit](experiments/mac16-adaptive-endurance/audit.json) covers
559.78 seconds from the initial worker inspection through the final
response, including headroom sampling. The final long checkpoint was
26.875 MiB above the first, within the 256 MiB screen allowance. The
[case ledger](experiments/mac16-adaptive-endurance/attempts/20261220T053729Z-27c57f96/cases.json)
preserves each response and guard sample. Replay the diagnostic and
mutation tests with `make perf-frozen-diagnostics-lint`.

This is a short single-worker observation on the 96 GiB M2 Max with
simulated 16 GiB selection. The structured cases disabled further tool
calls. They do not grade tool selection or demonstrate day-long stability,
simultaneous users, other chips or a signed installer.

### Calibrated reader interruption

AX-05/08/09 · 2026-12-20 UTC. The [registered fault test](experiments/mac16-adaptive-exit/plan.json)
waited for the first internal content frame of a strict JSON answer before
terminating the isolated reader. The harness checked its own child handle,
live executable, calibrated command, model and private socket. It left
the API running. Each next request used a different input.

| Transport | Chat Completions | Responses |
| --- | --- | --- |
| HTTP | 502, then exact answer | 502, then exact answer |
| SSE | Terminal error, then exact answer | Terminal error, then exact answer |

The [eight request records](experiments/mac16-adaptive-exit/attempts/20261220T061427Z-06b782a4/cases.json)
show one execution per request. No partial answer reached a client.
The initial reader and four replacements each started with a distinct
socket, an empty in-memory prefix scope, the same 1,024 and 2,048 row
mask and the same calibrated disk profile. Peak accounting reached
10.78 GiB under the 12 GiB guard. Replay the [audit](experiments/mac16-adaptive-exit/audit.json)
with `make perf-frozen-diagnostics-lint`.

This source experiment used simulated 16 GiB selection on the physical
96 GiB M2 Max. Short requests check restart behavior under normal
pressure. They do not establish disk restoration, matrix dispatch after
restart, behavior during pressure transitions or compatibility on another
GPU. The frozen reference and signed release gates remain separate.


### Prefix isolation during pressure transitions

AX-08/09 · 2026-12-20 UTC. Calibration authorizes matrix widths once.
A later child launch can drop all widths when memory pressure rises or
telemetry becomes unavailable. The original cache key still used the
calibration vote. All 12 injected transitions reproduced the same key
for vector and matrix children before the fix. This demonstrated a
namespace collision. It did not demonstrate incorrect generated text.

The reader now samples pressure once per launch under the backend lock.
The child command, diagnostic `metal_launch_rows` and disk key share the
result. The original vote stays in `metal_calibration.rows`. A running
child keeps its namespace until replacement. Version 2 keys exclude all
earlier adaptive checkpoints because their actual launch mask is unknown.
Normal expiry handles old files without clearing unrelated caches.

The [regression](../../tests/test_prefix_store.py) uses real temporary
checkpoint files and injected launch conditions. It covers three approved
masks and four adverse telemetry values, then reopens both states. The
[archive manifest](archives/adaptive-v1/manifest.json) binds earlier
plans to the exact reader and driver bytes used for each observation.
These checks do not require a GPU or establish physical memory pressure.

A [registered service check](experiments/mac16-adaptive-prefix/plan.json)
then exercised the actual IQ1 worker and temporary disk store on the
96 GiB M2 Max. It used 16 GiB planning and the 12 GiB guard. Only the
launch decision received injected telemetry. The real OS pressure stayed
normal at the observed boundaries. Each request used a different ticket.
Four explicit idle unloads separated the five requests.

| Launch | Pressure input | Approved rows sent to child | Disk operation | Cached tokens |
| --- | --- | --- | --- | ---: |
| 1 | Normal | 1,024 and 2,048 | Write | 0 |
| 2 | Warning | None | Write | 0 |
| 3 | Normal | 1,024 and 2,048 | Restore | 2,514 |
| 4 | Unavailable | None | Restore | 2,514 |
| 5 | Normal, different user | 1,024 and 2,048 | Write | 0 |

All five [responses](experiments/mac16-adaptive-prefix/attempts/20261220T064032Z-e0b89e9f/cases.json)
contained the exact new ticket. The [audit](experiments/mac16-adaptive-prefix/audit.json)
found zero disk errors and 10.85 GiB peak accounting. The final request
changed the user field under one API credential. Isolation across distinct
credentials, physical low-memory behavior and signed builds remain open.
The mask permits matrix dispatch on eligible shapes. This run did not
measure dispatch frequency or 32K latency.

### Revised 44-second service target

AX-03/08/09 · 2026-12-20 UTC. The current cold gate is inclusive at
44.0 seconds per complete first action. Historical 40-second verdicts
keep their original meaning. The [two-process protocol](experiments/mac16-adaptive-release44/plan.json)
retains every attempt after the launch-time cache fix.

| Source service | Cold Agent | Cold Code | Agent +1K | Code +1K |
| --- | ---: | ---: | ---: | ---: |
| [First](experiments/mac16-adaptive-release44/attempts/20261220T064741Z-016fa41f/cases.json) | 41.00 s | 45.99 s | 33.89 tok/s | 38.13 tok/s |
| [Second](experiments/mac16-adaptive-release44/attempts/20261220T065315Z-79067f43/cases.json) | 38.05 s | 39.49 s | 37.07 tok/s | 38.80 tok/s |

The [audit](experiments/mac16-adaptive-release44/audit.json) confirms exact
stream parity and zero initial reuse on a 96 GiB M2 Max with simulated
16 GiB planning. The first Code prefill alone took 44.54 seconds. Both
observations count. Run `make perf-adaptive-release-lint` to enforce
the current gate. Tool safety, other machines and signed qualification
remain separate from this latency decision.

### 0.8.0 freeze decision

On December 20 the release owner accepted the first Code result of
45.99200441688299 seconds for this candidate. The original 44-second
report stays false. [Replay the exception](../../scripts/check_080_freeze.py)
against both runs. The exception changes no accuracy or safety requirement.

The signed build stages the frozen Metal implementation, local calibration
and vector fallback with the stock IQ1_S catalog. It does not redistribute
the 1.61 GB model delta or enable the research first-turn tool policy.
The timing table describes the source experiment with that delta and policy.
Use the release receipt for evidence from the installer.

### AX-03 and AX-12 · Accounting for the Code miss

Run `uv run --locked python scripts/analyze_release44_budget.py` to replay
the [two reviewed launches](experiments/mac16-adaptive-release44/audit.json)
without starting a model. This calculation keeps the original score and
uses only the first uncached action in each workload.

| Code action | Wall | Prefill | Decode | Unattributed | Prefill budget at 44 s |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 45.9920 s | 44.5433 s | 1.4189 s | 29.83 ms | 42.5513 s |
| Second | 39.4914 s | 38.0770 s | 1.3799 s | 34.52 ms | 42.5856 s |

Even removing the entire first decode and residual leaves the first action
0.5433 seconds over budget. Holding those two costs fixed requires a 1.9920 s
reduction in prefill time (4.47%). This is a budget calculation, not a
measured optimization. Prefill accounts for 6.4662 s of the observed
6.5006 s difference. The residual cannot identify CPU stalls, GPU queue
delays or SSD reads inside prefill. The next diagnostic should bind ready,
submit, GPU start and GPU finish timestamps to the same request and batch,
then subtract overlapping spans before attributing a delay. Do not infer
causality from host occupancy or apply this result to the signed installer.
