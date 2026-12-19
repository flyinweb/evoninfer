# Architecture

The [agent execution design](../project/agent-execution.md) describes proposed task, provider and recovery contracts. The system boundary below describes the existing implementation.

## System boundary

EvonWork is a client of a selected inference server. Apple silicon inference, filesystem data ownership and remote credentials each have an explicit owner.

```mermaid
flowchart LR
  Browser[Browser] --> Studio[EvonWork client host]
  WebView[Tauri window] --> Studio
  Studio --> DB[(Local datasets and evaluation journal)]
  Studio --> API[Authenticated inference API]
  Studio --> Bot[Private EvonBot gateway]
  Bot --> Harness[DeepSeek Harness web host]
  Harness --> Bot
  Bot --> API
  SDK[OpenAI SDK or Pi] --> API
  API --> Scheduler[Embedded inferd resource queue]
  Scheduler --> Slots[Conversation slots]
  Slots --> Metal[Zig and Metal worker]
  Metal --> GPU[GPU and unified memory]
  Metal --> Disk[Checksummed APFS prefix pages]
  API --> Journal[(Server request journal)]
```

The desktop binary starts its own bundled EvonWork host on an ephemeral port. The native window pins top-level navigation to that host. An authenticated child frame may open the specific EvonBot gateway assigned by the host. The window has no shell, filesystem or generic Tauri IPC permission. Closing the app terminates its child process group. Web mode starts the same host from the CLI. Closing a client leaves an independently started inference server available for other clients.

The shared Playground persists a conversation per inference endpoint and the twelve latest wire exchanges. Its same-origin EvonWork relay snapshots the selected endpoint, accepts the two generation paths, passes the scoped trace decision and forwards only content type, status, recording state and request identity. Raw JSON and SSE reach the client with their original protocol semantics. A trace lookup uses the returned request ID. A validated local CI fixture supports a user-initiated tool continuation. Arbitrary tool execution belongs to the selected agent harness.

## EvonBot workspace

EvonWork ships its own client plugin in the public Harness sidebar and home branding slots. The private gateway adapts the pinned framework’s product copy and document title. Provider identifiers, plugin IDs, file contents and conversation data keep their original values.

A EvonWork library owns one Harness process and one loopback gateway. A filesystem lease serializes startup. Other EvonWork instances use an owner-only rendezvous record to attach. The gateway binds the workspace to the inference URL and credential and exchanges short-lived, one-use entry tickets for HttpOnly browser sessions. A same-origin wrapper frames the agent on its own origin. The gateway strips browser cookies and credentials before forwarding HTTP, streaming data or WebSockets to Harness. The upstream process sees a scoped model credential for model discovery and generation. The selected engine credential stays in the EvonWork host.

Harness owns workspace registration, disk sessions, tools, approvals, jobs and plugin settings. The app ships the pinned standalone runtime and native helpers as resources so opening EvonInfer skips agent extraction and startup. The EvonWork host reaps the agent on exit. An inherited lifetime pipe also closes when EvonWork is terminated abruptly. The inference service has its own ownership policy. [Implementation](../src/evoninfer/bot.py) · [Gateway](../src/evoninfer/bot_gateway.py) · [Upstream provider contract](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/docs/user/guide/providers.md)

## Request lifecycle

1. The HTTP layer enforces the loopback authority, origin, bearer credential, body framing and size limit. It generates a request ID on the server.
2. The adapter validates model, messages, tools and sampling options. A semaphore permit comes from the Rust library, which compiles inferd queue source directly. Waiting tool results receive bounded priority. The Python condition variable orders admitted callers and allows one active GPU owner.
3. Conversation ownership includes the caller scope and first user turn by default. The single-slot GGUF reader also supports an [explicit agent namespace](api.md#repeated-jobs-with-a-shared-prompt) scoped to the authenticated caller, user and leading system messages. It retains a long checkpoint and a rolling tail under the same two-state cap. A completed stream publishes the scope. Dispatch clears it until the next successful completion. The native reader still checks exact token IDs and removes divergent checkpoints. The controller selects a resident slot, parks an eligible tool conversation on eviction and renders a template suffix. The native worker shares immutable weights and selected workspace allocations. Each sequence owns its mutable KV, draft state and history. Compressed ring tails are restored on a slot switch.
4. Long-prefix lookup validates the caller scope, parent digest and actual block token IDs. Only complete blocks can be restored. The final prompt token remains live for logits. APFS transport stages bounded reads and verifies checksums before restoring state. A failed branch is removed and the request recomputes the affected suffix. The default grid has 2,048-token blocks. An operator may request a 256-, 512- or 1,024-token opening checkpoint for short catalogs. The next boundary rejoins the original grid, so longer prefixes do not require a new page at each small interval. The hot and APFS budgets are bounded independently.
5. The target verifies draft or historical candidates and commits the agreed prefix. The API encodes Chat Completions or typed Responses events, releases its permit on every exit path and commits a redacted request measurement when enabled.

## Architectural decisions

| Decision | Reason | Consequence |
| --- | --- | --- |
| Tauri 2 with the system webview | A single implementation can cover desktop, web and offline dataset workflows. | The distributed macOS client bundles a small host. Rust is required to build it from source. |
| System toolbar with a shared workspace | AppKit can follow the installed macOS material and accessibility settings while the browser shares the conversation and inspector code. | Two fixed actions reach only the owning WebKit view. EvonWork persists the workspace surface preference independently of an engine profile. |
| Native inference as a separate process | A server can serve Pi, SDK clients and multiple EvonWork instances simultaneously. | The downloadable client can run on a machine without model weights. |
| Embed the inferd queue and MFlashKV batch interface | GPU admission, slot policy and page transfer need native lifecycle and resource ownership. | Both components are pinned, compiled locally and retain their upstream notices. |
| Reference-verified DFlash and conservative headroom | Faster output is valuable only when the task still succeeds and state can fit. | Admission can return HTTP 429. Accuracy and throughput are evaluated together. |
| SQLite with WAL and a per-user evaluation lock | Browser, app and CLI need one consistent case catalog and run ledger. | One evaluation coordinator owns a run, while the API can admit multiple clients. |
| Explicit per-server telemetry | A remote GPU and local client can have different memory pools. | Missing or unsupported counters render as unavailable. |
| Timed, read-only local grading for bundled code suites | Source-code answers require executable unit tests and an explicit consent boundary. | The macOS grader requires an independent Python interpreter and sandbox support. |

## Data and failure boundaries

| Data | Owner | Lifetime |
| --- | --- | --- |
| Target and draft weights | Inference operator | Local read-only model files |
| Conversation KV, prompts in memory, temporary prefix pages | Inference worker | Process lifetime or eviction |
| API key / launch-ticket issuer credential | Owner-only state directory | Local file, launch credential expires with EvonWork |
| Remote credential | Selected EvonWork process | Until reconfiguration or exit |
| Dataset, run, case result and request references | EvonWork operator | Bounded SQLite retention |
| Request ID, timings and numeric native counters | Selected inference server | Recording optional; last 500 retained |
| Generated code module | Code grader | Temporary directory removed after grading |

The process model assumes one trusted OS user. API user strings partition cache reuse; bearer credentials authorize the entire local API. Apache-2.0 covers the original integration. Vendored files retain upstream notices. See the [security policy](../SECURITY.md) and [API contract](api.md).
