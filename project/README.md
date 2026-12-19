# Project management

Use the board to find the acceptance criteria and evidence for each requirement. Reference its stable IDs when opening an issue or pull request. Work is grouped into **Foundation**, **Studio**, **Validation** and **Distribution** milestones. [GitHub Issues](https://github.com/flyinweb/evoninfer/issues)

- [Agent execution roadmap](agent-execution.md) defines the Apple silicon execution contract, priorities and evidence gates.
- [Product requirements](requirements.md) define priorities, users, supported scope and measurable acceptance.
- [Requirements and issue board](STATUS.md) ties each requirement to a measurable acceptance condition and evidence or an outstanding issue.
- [Design and ownership](../docs/architecture.md) records component boundaries and architecture decisions.
- [Development and quality gates](../docs/development.md) lists the commands needed to verify a change.
- [Release checklist](release.md) distinguishes local verification from public distribution.
- [Product report](../docs/product-report.md) and [technical report](../docs/technical-report.md) present the outcomes and remaining risk.

## Triage and review

**Open** means an acceptance condition is pending. **In progress** means work has begun. **Verified** requires reproducible evidence. **External** identifies a decision, credential or platform outside the checkout. Severity P0 blocks safe local use; P1 blocks a stated release claim or distribution target; P2 affects convenience or unsupported scenarios.

The runtime maintainer owns admission, caching and numerical behavior. The client maintainer owns UX, desktop packaging and dataset management. The quality owner checks reproducibility, paired inputs, regressions and the evidence index. The release owner signs and publishes. These are roles used for triage without presuming named contributors.

For a benchmark change, record revisions, hardware, thermals or competing work when known, warmup, token budgets, correctness, concurrency and every failed trial. Do not close a performance issue using decode rate alone when the acceptance metric is correct tasks per minute or end-to-end latency.
