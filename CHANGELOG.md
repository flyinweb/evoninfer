# evoninfer changelog

## 0.1.0 release candidate · December 2026

- Integrated the pinned nanoattention Metal engine, inferd admission queue and MFlashKV batch interface for local multi-conversation inference.
- Added the macOS Studio client and browser console with a shared library, four bundled suites, private local state, hardware diagnostics and request-level timing.
- Added OpenAI-compatible Chat and stateless Responses, Pi configuration, scoped prefix restoration and reproducible correctness-weighted benchmarks.
- Added an optional short first checkpoint for same-scope tool catalogs, followed by the original 2,048-token cache grid. The native counter exposes the configured memory budget before the first cache fill.
- Named the application, package, command, provider and diagnostic routes `evoninfer`. Existing `nanoagent` commands and private state continue to work.
- Added build locks, an arm64 engine archive, a locally signed desktop installer, release gates and test reports.

See the [qualification record](docs/qualification.md) for workload-specific results, open numerical issues and public distribution status.
