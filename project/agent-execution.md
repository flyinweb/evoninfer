# EvonInfer · Agent execution on Apple silicon

Design and engineering backlog · 2026-12-19 · Proposed work, independent of the [shipped Mac release](../README.md).

EvonInfer is being designed as an agent inference and execution system for Apple silicon. A user should be able to give a Mac a task, leave it working, inspect what happened and resume safely. The unit of success is a verified outcome within a time, memory and permission budget. A faster wrong edit is a failed job.

## Current release candidate

AX-01/02/03/04/05 · [Frozen IQ1 Metal qualification](../docs/performance/frozen-mma.md#qualification-record-for-2026-12-19-utc).
The [matched source study](../docs/performance/frozen-mma.md#independent-matched-service-captures)
passed its repeat tolerance. The current limit is 44 seconds per task. The original 40-second challenge remains a historical metric. Preserve the
42.34 s observation and all prior failures. The next priority is AX-01/05.
The [guarded reader](../docs/performance/frozen-mma.md#guarded-first-call-qualification)
passed 187/200 exact first calls but only 21/30 complete abstentions.
The split source check reduced unwanted proposals on disjoint cases while
losing a correct call. Keep both policies out of automatic execution.
The [registered read study](../docs/performance/frozen-mma.md#requested-result-and-installed-capability)
prevented unwanted proposals on its authored cases but lost three valid
requests. The [scoped read checks](../docs/performance/frozen-mma.md#scoped-read-admission)
now isolate the host grant and resource identity from the generated
decision. The [guarded reader trial](../docs/performance/frozen-mma.md#scoped-read-model-trial)
blocked 21 of 32 valid requests. Reject automatic use. Keep host validation
independent of result classification. The [queued reset study](../docs/performance/frozen-mma.md#queued-client-cancellation)
preserved all four warm scopes and prevented abandoned inference.
The [active reset study](../docs/performance/frozen-mma.md#active-structured-stream-cancellation)
verified clean recovery and scoped reuse on both routes. The integrated
handler now checks silent strict streams every 100 ms. Track intentional
reader teardown separately from crashes in the next AX-02/08 study.
The [catalog removal study](../docs/performance/frozen-mma.md#catalog-removal-and-tool-applicability)
completed 460 strict judgments. Reject this veto. It would lose 12 previously
correct calls and keep one unwanted proposal. AX-01/05 needs independent
evidence of the result a tool returns before checking parameter support.
The [result-only trial](../docs/performance/frozen-mma.md#result-descriptions-and-required-inputs)
passed 64 authored contrasts but retained only 184 correct proposals and
permitted two negatives missing required inputs. Reject automatic use.
Automatic tool execution and promotion remain blocked.
The [AX-04/08 import trial](../docs/performance/frozen-mma.md#interrupted-offline-import)
recovered the exact IQ1 pair after two candidate process kills. The importer
is available to maintainers only. The [reader admission trial](../docs/performance/frozen-mma.md#admission-after-model-import)
rejected a damaged table before spawn and a healthy replacement mapping
before admission. Rollback succeeded. Verify supervised restart next.
The [chip routing matrix](../docs/performance/frozen-mma.md#m-series-dispatch-and-qualification)
limits the frozen reader to M2 Max. A [separate device-calibrated reader](../docs/performance/frozen-mma.md#device-calibrated-metal-candidate)
checks the local GPU at each launch and admits each IQ1 width independently.
The [first mixed endurance screen](../docs/performance/frozen-mma.md#calibrated-reader-endurance-screen)
completed 259 serial requests with one worker. The [calibrated child
interruption test](../docs/performance/frozen-mma.md#calibrated-reader-interruption)
closed four partial generations and recovered four exact answers on the same
API. The [launch mask fix](../docs/performance/frozen-mma.md#prefix-isolation-during-pressure-transitions)
separates vector and matrix disk checkpoints. Five source service launches
verified independent restores under injected telemetry. Next test distinct
API keys with the same user and prompt key through contention and revocation.
Real pressure, longer shared-user operation, physical 16 GB, other device
families and signed installer checks remain open.

## What the system optimizes

1. **Correctness and authority constrain every plan.** Preserve the task, model contract and approvals. A plausible function call is a proposal. Only the tool owner can authorize an effect.
2. **Time is spent on a path of dependencies.** Measure arrival to verified result, including admission, context construction, inference, tools, waiting and recovery. Identify the longest dependent path. Count overlapping CPU, GPU and SSD time only once. Break human approval waits out separately.
3. **Every byte competes for one Mac.** Model pages, KV and recurrent state, Metal scratch, speculative work and other apps compete for capacity and bandwidth. Charge shared allocations once, report pressure and swap alongside engine peak, and protect the foreground user.
4. **Repeated work needs identity.** A token prefix, a tool result and a verified file edit have different validity rules. Reuse each only while its dependencies hold. Cache eviction may cost time. It must never change what the agent is allowed to see or do.
5. **Progress must survive interruption.** A checkpoint can recover computation. Only an execution receipt can establish what happened outside the model.

Maximize **correct completed jobs per minute** at a fixed workload mix and concurrency, subject to these constraints. Report pass counts, latency to first useful action, P50/P95 completion time, worst queue wait, peak memory and, where measured, energy per correct job. Count failed jobs in elapsed time. Publish Agent and Code separately before pooling. Track observed tokens/s and model quality independently so a verbose answer cannot win a task comparison.

## Execution contract

```mermaid
flowchart TD
  Client[EvonBot, Pi or API client] --> Scope[Authenticate and bind task scope]
  Scope --> Admit[Admit, queue or explain limits]
  Admit --> Plan[Resolve provider, budget and context dependencies]
  Plan --> Run[Restore valid state and execute prefill and decode]
  Run --> Decision{Next step}
  Decision -->|Propose tool| Owner[Tool owner checks authority and records intent]
  Owner --> Receipt[Execute or decline and return receipt]
  Receipt --> Plan
  Decision -->|Answer| Verify[Check outcome and finish or report failure]
  Decision -->|Wait or suspend| Save[Save cursor and release resources]
  Save --> Admit
```

- **EvonInfer** owns inference admission, scheduling, token and state identity, provider dispatch, cancellation and usage. A task binds an authenticated scope, task and branch IDs, input revisions, a deadline, resource limits and an execution plan. A step records its dependencies, attempt, output digest, timing and terminal status.
- **EvonBot or the external harness** owns the workspace, user intent, authorization, tool effects and outcome verification. Treat returned content as untrusted data. Record an operation ID, approved argument digest and receipt. Recheck permissions on resume. For an uncertain write, reconcile with the tool or ask the user. Never blindly replay it. External clients may return results without durable receipts. Mark their effects unverified.
- **EvonWork** exposes Work and Server. Work shows progress, pending decisions, cancellation and recovery. Server explains the chosen profile, limiting resource, per-key usage, fallback and self-check. Ordinary OpenAI-compatible calls need no task extensions. Durable orchestration is opt-in, with explicit scope and expiry. No implicit access to the client's files.
- **Provider contract** separates model identity from execution strategy. Extend the [provider registry](../src/evoninfer/engine/providers.py) with capabilities for prefill, decode, state import/export, abort, memory estimates and diagnostics. Bind each reviewed plan to chip, OS, weight and tokenizer digests, runtime revision, state format and workload. Unsupported state falls back to clean recomputation. No unreviewed engine download or silent precision downgrade.

For example, after reading revision A, an agent proposes an edit against A. If another client writes revision B, invalidate dependent results, reread and replan. If the worker dies after applying the edit, check its receipt and resulting file digest before continuing. Reuse an unchanged system prefix only under the same authorized scope. Finish after checking the requested change and tests.

## Delivery order

These priorities govern the execution-system program. Daily installer checks remain [separate](release.md). Every row below is open until the stated evidence exists. The first seven rows retain the original technical work.

| ID | Priority and owner | Deliverable | Exit evidence |
| --- | --- | --- | --- |
| AX-01 | P0 · Quality | Choose an operation or abstain, then generate typed arguments grounded in the request and receipts. | Product path reaches 186/200 first calls, stretch 198/200. Zero unwanted calls on independent negatives. Report false blocks separately. |
| AX-02 | P0 · Runtime | Incremental context with stable tool definitions, immutable prefix blocks and paired KV/recurrent checkpoints. | Exact cold replay parity on unchanged, edited and forked histories. Sustained 32K Agent rate at least 30 output tok/s, including restore and follow-up costs. |
| AX-03 | P0 · Metal | Profile the full cold pass before specializing IQ1/IQ2 layouts, grouped expert multiplication, attention and fused dequantization. | Zero reused tokens, matched outputs and lower cold latency in both orders. Retain the separate 30 tok/s cold-inclusive Agent challenge. |
| AX-04 | P0 · Model | Fit Qwen4-35B-A3B to a 16 GB Mac. Select precision per tensor or expert by avoided errors per MiB. Compare clean teacher distillation against refitting. | Improve first-call accuracy against frozen weights, preserve Agent and Code, enforce 12 GiB combined engine peak. No evaluation examples in training. |
| AX-05 | P0 · Runtime | Enforce strict structured answers on both API routes. Separate automatic tool selection from typed receipts. Compile supported schemas and reject unsupported constraints explicitly. | No malformed completed answers or disabled tool dispatch. Preserve raw values. Count structural failures, wrong values, retries, truncations, lost prefix hits and latency separately. Require independent Agent and Code replay. |
| AX-06 | P1 · Metal | Pipeline bounded SSD row reads, CPU preparation and Metal compute. Cancel stale prefetch. | Trace actual overlap, useful bytes, read amplification, stalls and pressure. Keep only a net task gain without quality loss. |
| AX-07 | P1 · Runtime | Search a bounded set of reviewed plans and explain the chosen one. | Replay selection and fallback from a redacted report. A failed check cannot promote a plan. Restore the last known good plan. |

### Additional system requirements

| ID | Priority and owner | Deliverable | Failure test and acceptance |
| --- | --- | --- | --- |
| AX-08 | P0 · Runtime | A resumable task graph, bounded step and time budgets, cancellation and an explicit wait state. | Cancel while queued, decoding or waiting for a tool. Release the slot, stop dependent steps and retain an accurate terminal status. Detect repeated no-progress loops. |
| AX-09 | P0 · Runtime | A shared-memory admission controller for weights, context, scratch, draft and I/O buffers across all slots. | Force simultaneous cold starts and inject memory pressure. Admit only feasible reservations. Shed optional work, queue or refuse with a reason before exceeding the cap. Never silently truncate. |
| AX-10 | P0 · Client | A durable effect journal, revision checks and recovery across service restarts. | Crash before dispatch, after a write and before receipt persistence. No duplicate write or false completion. An unknown effect remains pending reconciliation. |
| AX-11 | P0 · Security | Scope state by principal, workspace, policy and branch. Keep secrets out of traces. Authenticate local and trusted-network clients. | Change keys, revoke a grant, edit a file, switch models and replay stale handles. No cross-scope reads or unauthorized effects. Purge expired state. |
| AX-12 | P0 · Quality | Verify the final result and attribute time across a complete task using correlated, redacted events. | Replay a multi-file change, failing test, tool rejection and recovery. A correct call with a wrong final file fails. Reconcile wall time and API accounting without storing prompt text by default. |
| AX-13 | P1 · Runtime | Schedule interactive decode, chunked cold prefill and returning tool calls fairly. Release compute while waiting. | Mix a long reader with short chats and four independent keys. Report per-key tail latency, queue starvation, cancellations and correct jobs/min at the same load. |
| AX-14 | P1 · Runtime | Distinguish exact state reuse from semantic context selection. Track file, tool and permission revisions. | Mutate a dependency and compare with a clean replay. Keep summaries, retrieval and compressed prompts in a separately graded lane. |
| AX-15 | P1 · Mac | Adapt to battery, thermal pressure and foreground demand. Compare sustained service with notebook use. | Run a sustained soak with reported power source, memory pressure and throttling. Show task latency, energy when available and recovery after pressure clears. |
| AX-16 | P1 · Quality | Qualify providers, profiles and rollback with a reproducible cross-hardware suite. | Validate numerical parity, tool and task grades, failure recovery, peak memory and offline startup per supported cell. A missing measurement stays unknown. |
| AX-17 | P2 · Research | Investigate speculative branches, optional Recirculation and ANE offload for independently measurable stages. | Include transfer, synchronization and discarded work. No external side effects on speculative branches. Keep disabled unless matched end-to-end evidence justifies promotion. |

## Hardware and operating policy

Detect chip family and variant, memory, available disk, OS, accelerator capabilities and pressure. Apply the requested workload and explicit user limits. Filter for compatibility and safe residency before ranking by task quality, completion latency and cost. Start one owner per model, run preflight and live checks, then show selected weights, backend, context, concurrency, limits, evidence and fallback reason. Keep a manual override within hard limits. Never train on private trajectories by default.

| Total Mac memory | Engineering focus | What must be proved |
| --- | --- | --- |
| 16 GB first | IQ1 mixed precision, bounded mapped PLE rows, one active slot, checkpoint spill, no assumed draft headroom | Physical 16 GB validation under the 12 GiB engine limit, first-call and negative gates, both 32K tasks, foreground responsiveness |
| 32 GB | IQ2 or higher precision when feasible, compare targeted higher-precision layers with a draft using the same memory | Exact edits and tool arguments, long-context stability, latency versus quality per additional GiB |
| 64 GB | Q4 and eligible DFlash2, tune proposal length against acceptance and scratch use | Target-only parity, 32K task grades, first action and concurrent tail latency |
| 96 GB and above | Q4, larger scoped state pool and continuous batching, compare single-user and shared policies | Long-session parity, per-key isolation, fairness and sustained throughput under load |

These are experiments per chip and workload. See the [hardware matrix](../docs/performance/mac-hardware-matrix.md) and [current setup](../docs/mac-startup.md) for existing policies. Disk-backed IQ1 and IQ2 currently default to 16K. A 32K study does not change that default. Notebook mode favors responsiveness. Opt-in shared mode on a Mac mini or Studio needs separate keys, quotas, revocation and audited local service recovery, including on a private network.

## Evidence and next decisions

**AX-05 is required for machine-readable answers.** The
[32K receipt study](../docs/performance/experiments/mac16-receipts/review.json)
passed four strict jobs across two tasks. A separate
[provider contract regression](../tests/test_structured.py) showed that
validating only the first choice could admit an unverified second answer.
Legacy function calls could also pass alongside valid text or a truncated
answer. Check the complete envelope on both API routes and validate
constrained reader frames before merging them. Keep usage-only trailers.
Run `make structured-lint` on every source change. The
[two-tool study](../docs/performance/experiments/mac16-nested/review.json)
then passed both nested Agent receipts on IQ1_S, but both Code jobs
selected the wrong operation before reaching the schema. The
[stable catalog study](../docs/performance/experiments/mac16-catalog/review.json)
matched both Agent prefixes but still missed both Code operations, even
with a named request and both descriptions in the native template.
Keep plain catalog retention experimental. The
[split operation study](../docs/performance/experiments/mac16-split/review.json)
completed 4/4 positive jobs and 2/2 independent negatives versus 2/4 and
2/2 direct. Two model stages produced the first proposed action. This
small diagnostic does not qualify the product. The [full catalog screen](../docs/performance/experiments/mac16-bfcl-split/review.json)
then got 192/200 operation names right but only 170/200 exact proposals,
with two unwanted proposals on 30 negatives. Reject this split protocol.
Only 180 field decisions could admit correct values. Require a grounded
choice of fields and an independent abstention check before repeating
the cohort. The [bounded vocabulary](../scripts/compile_tool_choices.py)
has offline shape coverage only. Next measure checkpoint replay at the
task boundary and count the cost of every stage.

Record explicit provider refusals separately from malformed
JSON, wrong values and truncation. Both API routes must withhold a refused
answer even when it also contains schema-valid JSON. Require actual Metal
generation separately from offline validator tests.

The [16 GB service gate](../docs/performance/agent-code-32k.md#16-gb-service-targets-and-exact-1k-increments) links AX-01, AX-02 and AX-03. Preserve at least 186/200 requested first calls. Require separate negative safety checks and every verified 1,024-token increment above 30 output tokens per API second. After the running service completes an unrelated long request, require each unseen zero-hit request to return its first complete action in at most 44 seconds. Exclude service startup, first weight load and warmup from the target. Use two distinct processes. A faster batch size needs matching accuracy evidence.

On 2026-12-19 the [expert refit](../docs/performance/experiments/mac16-mixed-expert/review.json) scored 180/200 on the unmodified API path. [Guidance plus refit](../docs/performance/experiments/mac16-expert-guidance/review.json) reached 184/200 in a diagnostic. Neither clears the [93% floor](../scripts/tool_qualification.py). A [separate narrow holdout](../docs/performance/experiments/mac16-direction-holdout/review.json) had 17 unwanted calls on 20 negatives. Its shadow selector flagged 16 of those 17. Keep it out of production. A blocked proposal still counts in the raw model report.

In the [same diagnostic ledger](../docs/performance/experiments/mac16-expert-guidance/attempts/20261218T180429Z-689ca311/cases.json), 27,703 initial Agent tokens took 44.32 s to prefill out of 45.90 s across three API requests. At 64 actual output tokens, 30 tok/s permits 2.13 s for all three requests combined. Even eliminating all other time would require over 20 times faster prefill in this case. This is a feasibility bound for one trace, not a forecast. These source runs used a 96 GiB M2 Max with simulated 16 GiB selection and a real 12 GiB guard. They do not qualify a physical 16 GB Mac or a signed build.

1. **Measure before specializing (AX-12, AX-03, AX-09).** Reconcile existing request spans, identify missing timestamps, then measure attention, routed projections, dequantization, page waits and synchronization on the critical path. Check tracing overhead with a matched control. Choose the next kernel by removable wall time. Publish a revised feasibility bound if immutable costs exceed the budget.
2. **Prove the first decision (AX-01, AX-04, AX-05).** Separate unsupported requests, wrong tool, unsupported argument, invalid representation and missing finish. Compare a schema-driven generator with the same weights and a single-pass control. Train and tune only on disjoint data. Freeze new positive and negative cases before evaluation. Use the safety and correctness gates together.
3. **Prove a whole session (AX-02, AX-08, AX-10, AX-11).** Freeze a second workload before testing. Include first load, unchanged continuation, a fork, a repository edit, pressure eviction, restart and revocation. Compare against full replay. Report the complete session and the predeclared continuous segment separately, including misses and rehydration. A warmed segment never qualifies the cold challenge.
4. **Expand only with evidence (AX-06–07, AX-13–17).** Repeat per hardware cell and compare one user with multiple keys. Promote only reviewed plans through self-check and a reversible rollout. Preserve the prior default on failure.

Use the [32K protocol](../docs/performance/agent-code-32k.md) with 27,500–28,672 actual input tokens and 4,096 reserved output tokens on every turn. Report action, tool receipt and follow-up separately. Cold means zero reused prompt tokens. Record OS page-cache and service startup conditions separately. Keep the frozen API clock for the 30 tok/s challenge and the complete user clock for verified jobs. Keep [100 tok/s and throughput uplift studies](../docs/performance-acceptance.md) independent. Follow the [journal](../docs/performance/README.md) for each experiment and the [signed release checklist](release.md) for any delivery claim.

The [single-action experiment](../docs/performance/experiments/mac16-serial-actions/review.json)
passed the AX-01 positive floor on 2026-12-19 with 187/200 exact first
calls. Automatic selection remains blocked by five raw unwanted calls
and five truncations across 30 independent negatives, with one overlap.
Recheck both error classes whenever reader behavior changes. A rejected
frame never earns an abstention pass.
