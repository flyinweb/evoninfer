# EvonWork changelog

## 0.1.0 Preview 3 · December 11, 2026

- Fixed the extra dark rectangle behind Settings. The workspace is visible around the rounded setting groups in the Mac client and browser.

- Added the opt-in agent throughput profile to the release-source server. It restores a matching system and tool prefix and verifies speculative proposals against the target model.
- Model setup and `evoninfer models fetch` now share resumable downloads with a configurable limit of one to eight connections across files and ranges. Partially downloaded weights survive a process restart.

## 0.1.0 release candidate · December 2026

- Expanded the workspace to fit wide displays and made the model picker and weight comparison readable in dark and light appearances.
- Fixed silent local Qwen turns in EvonBot, added a lightweight Chat preset and distinguished incomplete streams from completed replies in Model activity.
- Named the client **EvonWork**, the agent **EvonBot** and the inference workspace **EvonInfer**. Existing CLI commands, API routes and local library paths remain compatible.

- Redesigned EvonInfer and EvonBot for the Mac and browser with Refract materials, light and dark appearances, keyboard-operated inspectors and persistent mode selection.
- Added the full DeepSeek Harness workspace with local Qwen inference, file tools, approvals, recoverable conversations and optional per-call activity.
- Integrated the pinned nanoattention Metal engine, inferd admission queue and MFlashKV batch interface for local multi-conversation inference.
- Added the macOS EvonWork client and browser console with a shared library, four bundled suites, private local state, hardware diagnostics and request-level timing.
- Added OpenAI-compatible Chat and stateless Responses, Pi configuration, scoped prefix restoration and reproducible correctness-weighted benchmarks.
- Added an optional short first checkpoint for same-scope tool catalogs, followed by the original 2,048-token cache grid. The native counter exposes the configured memory budget before the first cache fill.
- Named the application, package, command, provider and diagnostic routes `evoninfer`. Existing `nanoagent` commands and private state continue to work.
- Added build locks, an arm64 engine archive, a locally signed desktop installer, release gates and test reports.

See the [qualification record](docs/qualification.md) for workload-specific results, open numerical issues and public distribution status.
