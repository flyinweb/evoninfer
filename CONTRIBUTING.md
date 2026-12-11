# Contributing

Contributors follow the [community conduct policy](CODE_OF_CONDUCT.md).

Start with the [project board](project/STATUS.md), [architecture](docs/architecture.md) and [development setup](docs/development.md). Original contributions are licensed under Apache-2.0. Retain source provenance and terms when updating an upstream component.

## Change workflow

1. Identify a requirement or open an issue. Include the affected workflow, acceptance criteria and how to reproduce the current result.
2. For a cross-component change, record the design decision, state ownership, failure behavior and compatibility impact in the architecture document.
3. Keep an implementation change reviewable. Add a regression test for the changed boundary. Benchmark changes to inference using the same model revisions, inputs, reasoning, concurrency and cache state on both sides.
4. Attach test results, platform details, failures and any follow-up issue to the pull request. Check the release board against the current evidence. Mark an issue verified only after its stated acceptance criteria pass.
5. The release owner builds from the selected revision, verifies the app and disk image, checks provenance and runs the release audit. Publication and notarization belong to the release owner.

## Code style

Owned Python follows the [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html) with Ruff formatting, 80-column wrapping, descriptive public docstrings and explicit exceptions. Prefer established modules, typed boundaries and named, single-purpose functions. JavaScript uses ES modules and Prettier; Rust uses rustfmt; Zig uses zig fmt. Format owned changes and keep imported upstream code recognizable. Exhaustive reformatting of vendored code obscures upstream comparisons.

Keep all distributed UI, documentation, errors, schemas and fixture labels in English. UI changes must support keyboard navigation, narrow viewports, offline first launch, connected state and backend failures. Unit tests use contract doubles. Numerical and performance claims require a native engine and identified hardware. [Security policy](SECURITY.md)

## Performance review

Start a performance experiment by committing its plan. Include the case file, the baseline repeat and the engineering decision in review. The same journal records experiments that lost quality or disproved a hypothesis. [Performance workflow and worked examples](docs/performance/README.md)

Run `make lint` for every change. Publish performance claims through the dedicated `make perf-lint` review. A claim about revised native code, model locks or benchmark inputs needs a matching reference Mac run. The checks cover cached upstream nanoattention, a separate seeded cohort, single-client agent throughput, code, math and multi-turn quality. Candidate-only results belong in the review until each applicable check passes. [Performance acceptance and reproduction](docs/performance-acceptance.md)

## Publishing Mac releases

Every daily Mac release and preview qualifies its exact signed installer with an offline launch, streamed answer and verified agent tool call. The original build and date stay attached to each published performance number. [Release requirements](AGENTS.md) `make site-lint` is part of `make lint`. Run it before sending a change to an installer, a public metric or a download link. [Release commands](website/README.md#evidence-and-publication)

Each Mac release includes an English blog article and changelog entry. Maintain both in the release article and regenerate the site. [Publishing an article or release note](website/README.md#publish-an-article-or-release-note)
