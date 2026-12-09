# NANO-024 · Independent agent and code quality

**Priority** P1 · **Owner** Quality · **Milestone** Validation

Bundled suites are deliberately small. A new agent performance profile can outperform stock on CI tools and still regress on code, general tool selection or ten-turn state. Use the shared library to reproduce the case, keep the input and test revision, and identify whether the failure arose in transport, tool choice, generated values, formatting or final program behavior.

**Acceptance**

- Keep the eight original GSM8K row IDs, three complete code exercises, four tool tickets and both ledger seeds as stable smoke coverage.
- Compare the next candidate and baseline at the same reasoning effort, output budget, model revisions and grading configuration.
- Run a held-out multi-tool suite and independently selected code-editing tasks. Compare per-case pass sets, time to a correct result and output budgets. Store per-stage counters separately.
- Preserve every failed run. A high token rate or an individually passing unit test cannot substitute for a completed task.

**First independent comparison.** Six BFCL V4 cases used identical input hashes across clean stock and the packaged engine. Stock passed case 105. The package passed 82 and 164, and lost 105. The official simulator identified an execution-response mismatch in that trading workflow. Four rows were new to the earlier three-case research comparison. [Stock grades](../../docs/evidence/bfcl-stock.json) · [Integrated grades](../../docs/evidence/bfcl-packaged.json)

The [technical report](../../docs/technical-report.md) and [qualification record](../../docs/qualification.md) describe the available hardware and quality evidence.
