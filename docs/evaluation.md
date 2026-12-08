# Evaluation guide

The library ships inside both clients. Browse, search, create, import and export without downloading datasets. Model execution requires a reachable inference endpoint.

| Dataset | Coverage | Pass condition |
| --- | --- | --- |
| Agent work orders | Four local CI lookup scenarios | Correct tool, ticket, status and a fresh runtime receipt |
| GSM8K | Eight published test questions selected by fixed row index | Final numeric answer matches the reference |
| Aider Python | Transpose, Wordy and Bowling, with 12, 25 and 31 upstream tests | Entire exercise passes, with at most one feedback-based repair |
| Long-horizon ledger | Two seeded ten-turn inventories | Correct independent state at every turn and correct final handoff and balances |

Source releases and terms are recorded in [third-party notices](../THIRD_PARTY_NOTICES.md). Every built-in has a stable identifier, and every run records the SHA-256 of its dataset. `nanoagent selftest` verifies the packaged fixture manifest without contacting a model server.

## Run and inspect

```sh
uv run --locked nanoagent datasets list
uv run --locked nanoagent run agent-tools --limit 1 --effort off
uv run --locked nanoagent run gsm8k
uv run --locked nanoagent run long-iteration
uv run --locked nanoagent run aider-python --allow-code-tests
```

In Studio, select **Datasets**, choose a card and click **Run evaluation**. Each result shows completed cases, individual duration, grade, request IDs and availability of traces. Cancellation applies between model calls. A newly started coordinator labels a previous abandoned run interrupted. Code grading requires explicit opt-in. Built-ins can be exported and inspected; custom import accepts only declarative exact-text and numeric cases.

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
uv run --locked python -m nanoagent.benchmark --clients 4 --jobs 8 --seed 1208 --output trial.json
uv run --locked python -m nanoagent.benchmark --clients 4 --jobs 8 --seed 1208 --reference-lines 160 --output long-prefix.json
```

Compare runs with the same seeds, input hashes, context, weights, reasoning, client count and prompt shape. Record warmed performance separately from startup. Correct jobs per minute counts only successful outcomes and includes wall time for failed work. End-to-end tok/s divides all generated output by elapsed time; native decode tok/s divides output by measured decode time. A performance claim requires per-case correctness, an explicit baseline and repeated measurements. Small fixed subsets have limited statistical power. [Technical report](technical-report.md)
