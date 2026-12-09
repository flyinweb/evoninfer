# Evaluation guide

The library ships inside both clients. Browse, search, create, import and export without downloading datasets. Model execution requires a reachable inference endpoint.

| Dataset | Coverage | Pass condition |
| --- | --- | --- |
| Agent work orders | Four local CI lookup scenarios | Correct tool, ticket, status and a fresh runtime receipt |
| GSM8K | Eight published test questions selected by fixed row index | Final numeric answer matches the reference |
| Aider Python | Transpose, Wordy and Bowling, with 12, 25 and 31 upstream tests | Entire exercise passes, with at most one feedback-based repair |
| Long-horizon ledger | Two seeded ten-turn inventories | Correct independent state at every turn and correct final handoff and balances |

Source releases and terms are recorded in [third-party notices](../THIRD_PARTY_NOTICES.md). Every built-in has a stable identifier, and every run records the SHA-256 of its dataset. `evoninfer selftest` verifies the packaged fixture manifest without contacting a model server.

## Run and inspect

```sh
uv run --locked evoninfer datasets list
uv run --locked evoninfer run agent-tools --limit 1 --effort off
uv run --locked evoninfer run gsm8k
uv run --locked evoninfer run long-iteration
uv run --locked evoninfer run aider-python --allow-code-tests
```

In EvonWork, select **Datasets**, choose a card and click **Run evaluation**. Each result shows completed cases, individual duration, grade, request IDs and availability of traces. Cancellation applies between model calls. A newly started coordinator labels a previous abandoned run interrupted. Code grading requires explicit opt-in. Built-ins can be exported and inspected; custom import accepts only declarative exact-text and numeric cases.

## Custom schema

```json
{
  "version": 1,
  "id": "arithmetic-smoke",
  "name": "Arithmetic smoke",
  "description": "Verify a short numerical response.",
  "category": "math",
  "cases": [{"id":"six-by-seven","kind":"number","prompt":"What is 6 times 7?","expected":"42"}]
}
```

Use a unique lowercase dataset and case ID, with letters, digits and hyphens. A custom set contains 1–100 cases, each with a prompt up to 8,192 characters. The upload limit is 512 KiB. The workspace can hold 100 custom datasets and the latest 100 runs. Export a custom dataset before removing it.

## Performance methodology

```sh
uv run --locked python -m evoninfer.benchmark --clients 4 --jobs 8 --seed 1208 --output trial.json
uv run --locked python -m evoninfer.benchmark --clients 4 --jobs 8 --seed 1208 --reference-lines 160 --output long-prefix.json
```

For stock-versus-integrated qualification, build a separate clean copy of the stock revision named in the technical report. Give the comparison both paths. The optional energy meter samples macOS CPU and GPU counters across each fresh arm. The reported joules include background system activity.

```sh
uv run --locked --extra inference python scripts/compare_local.py \
  --stock-checkout /path/to/stock --stock-binary /path/to/stock/zig-out/bin/nano \
  --seed 1208 --seed 1209 --seed 1217 --seed 1301 --output paired.json
uv run --locked python scripts/recurrent_agent.py --url http://127.0.0.1:18767/v1 \
  --seed 131 --seed 132 --seed 133 --output recurrent.json
```

For a longer single-client test, `--jobs 32 --startup-jobs 4` reports both all 32 jobs and the complete transactions after the first four. Use `--shared-prefix-scope` for separate conversations owned by the same tenant. A new scope is generated on each invocation. The optional `--compact-report` changes the system instruction to request a two-field final answer. Compare that prompt only with the same contract.

The recurrent workload uses the immutable [runbook fixture](../scripts/fixtures/recurrent-runbook.txt) and records its SHA-256 in each trial. Product documentation can evolve independently of the benchmark input.

The recurrent harness sends two real requests per ticket through one continuing conversation. A pass needs the exact tool and arguments, a final answer, the unique correct status and the unique fresh receipt. User-turn proposals are an explicit experiment. Use `--user-hint-width 32` to test them, `--hint-warmup 3` to delay them for three completed observations, and `--capture-failures` to inspect text from these synthetic cases. The default uses the server's normal policy.

Use `--moe-mode 0` to select the default bucketed expert verifier and `--moe-mode 1` to select its alternative grouped path on eligible rows. The option applies to each request in the run. For a paired comparison, warm both modes, give each the same seeds and a fresh conversation scope, and reverse their order on the second seed. Compare correct tickets per minute alongside output-token throughput, since the generated lengths can differ.

The four-client harness accepts the same option. For example, `python -m evoninfer.benchmark --moe-mode 0 --seed 2621 --jobs 8 --clients 4 --reference-lines 160 --output mode0.json` grades eight two-turn tickets. Supplying a mode creates a fresh tenant for that invocation and allows prefix sharing among its four clients. Select mode 1 with the same seed and compare the case input hashes and individual passes.

## Independent multi-turn tasks

The optional BFCL runner loads six published rows directly from the pinned Gorilla repository. It uses the official in-memory vehicle, travel, trading and ticket simulations and the upstream multi-turn state and response checker. Stock and integrated servers use the same rows, tool schemas, output limit and reasoning setting. Every row has a SHA-256 fingerprint. This six-case diagnostic covers part of one category. [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) · [Pinned source and fixtures](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard)

```sh
git clone --filter=blob:none https://github.com/ShishirPatil/gorilla.git
git -C gorilla checkout 6ea57973c7a6097fd7c5915698c54c17c5b1b6c8
uv run --locked python scripts/bfcl_holdout.py --checkout gorilla \
  --url http://127.0.0.1:18767/v1 --output bfcl.json
```

Compare runs with the same seeds, input hashes, context, weights, reasoning, client count and prompt shape. Record warmed performance separately from startup. Correct jobs per minute counts only successful outcomes and includes wall time for failed work. End-to-end tok/s divides all generated output by elapsed time; native decode tok/s divides output by measured decode time. A performance claim requires per-case correctness, an explicit baseline and repeated measurements. Small fixed subsets have limited statistical power. [Technical report](technical-report.md)
