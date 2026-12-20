# EvonWork changelog

<!-- generated release history -->

## v0.9.0 · 2026-12-20

- Compare the original IQ1_S weights with the optional MemoryLake-Agent-IQ1 refit.
- Reuse local files and resume a verified download from either host.
- Check for new weights separately from app updates.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.9.0/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.9.0)

## v0.8.0 · 2026-12-20

- Try the 32K IQ1_S reader with a local Metal check for your GPU.
- Keep cached prompts separate when the reader changes after a restart.
- Read update highlights offline and mute notifications independently of daily checks.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.8.0/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.8.0)

## v0.7.0 · 2026-12-18

- Pick a task in Model setup to preview an example, memory budget, context and performance reference. The self-check records your selection.
- Try experimental 32K readers for disk-backed IQ1_S and IQ2_XXS. Everyday work keeps the 16K default.
- Reuse matching private prompts on eligible 16 GB Macs, or choose Q4 with DFlash2 at 32K on eligible 64 GB Macs and 64K on 96 GB Macs.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.7.0/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.7.0)

## v0.6.0 · 2026-12-16

- Run preflight and live checks in Server, review ten recent reports and preview a JSON export.
- Compare Qwen4-35B-A3B profiles for your chip and memory. Calibrate candidates with local tasks before applying changes.
- New Work browser profiles allow all websites. Switch to Ask first for per-site approval or turn off Browser use to stay offline.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.6.0/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.6.0)

## v0.5.0 · 2026-12-15

- Browse websites and check Mac app access in Standard or Workspace essentials. Manage saved websites and inspect Mac permissions from Work.
- Follow active requests in Live traces. With MLX Q4 and DFlash2, the optional Agent throughput profile can verify draft tokens on the first file edit.
- Model setup separates SSD space, the engine limit and memory for macOS. The disk-backed IQ1_S profile uses a 12 GiB engine limit on a 16 GB Mac.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.5.0/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.5.0)

## v0.4.0 · 2026-12-14

- Choose Browser before the first message of a new Work session to open pages, read controls, fill fields and select options with local Qwen.
- Each browser task runs a native arm64 Lightpanda process on demand and prompts for the origins it may operate. A repeated unchanged page read lets the local model finish its reply.
- The optional Computer use plugin ships with its matching upstream-signed Mac helper and a permission panel for application access.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.4.0/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.4.0)

## v0.3.1 · 2026-12-14

- Workspace essentials is the initial preset for new Qwen tasks below 32,768 tokens. It supports conversation and local text file reads, searches and edits.
- Q4 target-only serving now uses the native operations available without draft weights, including across consecutive tool calls.
- On eligible Apple silicon Macs, automatic setup chooses 32,768 or 65,536 tokens according to physical memory and configured budgets. Saved choices remain available.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.3.1/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.3.1)

## v0.3.0 · 2026-12-12

- Open the server icon in the macOS menu bar to start or stop local inference and inspect live usage.
- Enable background operation to keep the API available after quitting the client, start it at user login and recover from a crash.
- Select Agent throughput in Model setup when using the Q4 target with DFlash2. The release also includes the optional M2 Max research archive and its original case ledger.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.3.0/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.3.0)

## v0.2.1 · 2026-12-11

- Click either the DFlash2 checkbox or its label in Model setup. The option and the neighboring download control fit in their own fields as the window narrows.
- Work and Server reserve space beside the Mac window controls while keeping the compact title bar.
- The Server toolbar shows a play icon to start a local engine, a restart icon for an engine you own, or a settings action for an engine managed elsewhere.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.2.1/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.2.1)

## v0.2.0 · 2026-12-11

- Work and Server now sit beside the Mac window controls. The first-visit guide opens either workspace and can be replayed from Help.
- Server can start a prepared local engine or restart a running engine. Settings offers Save and restart after a profile change.
- Usage shows connections, requests, errors and token counts by application key. The workspace can manage separate keys for family members or team clients.
- Eligible 96 GiB Macs start new profiles with a 65,536-token context when the configured memory budget permits it. Saved explicit settings take precedence.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.2.0/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.2.0)

## v0.1.0-preview.3 · 2026-12-11

- Added resumable model downloads to the wizard and CLI with one to eight connections across files and ranges. Partial transfers survive a restart.
- Fixed the extra dark rectangle behind Settings on Mac and web. The workspace is visible around the rounded field groups.
- Added an opt-in agent throughput profile that restores matching system and tool prefixes and verifies speculative proposals against the target model.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.1.0-preview.3/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.1.0-preview.3)

## v0.1.0-preview.2 · 2026-12-10

- Added daily update checks, optional background downloads and installation on normal quit.
- Added bounded console retries and a manual recovery action after repeated failures.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.1.0-preview.2/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.1.0-preview.2)

## v0.1.0-preview.1 · 2026-12-09

- Bundled EvonBot, EvonInfer, their runtimes, the code grader and four evaluation datasets in a signed Apple silicon installer.
- Added local setup with pinned Q4 weights, an optional DFlash2 draft and verification of existing snapshots.

[Release deep dive](https://evonwork.vercel.app/blog/releases/v0.1.0-preview.1/) · [GitHub release](https://github.com/flyinweb/evoninfer/releases/tag/v0.1.0-preview.1)

<!-- end generated release history -->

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
