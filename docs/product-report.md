# EvonWork product report

## EvonWork 0.9.0 for Apple silicon

Start in **Server → Model setup** to review the recommendation for your chip and installed memory. On a 16 GB Mac, the IQ1_S plan reserves 4 GiB for macOS and other apps, gives the engine 12 GiB and needs 19.81 GiB for the original weights on disk. For the 32, 64 and 96 GB options see the [hardware matrix](performance/mac-hardware-matrix.md). The matrix identifies which combinations still need testing.

In **Server → Diagnostics → Self-check**, inspect a preflight before downloading anything, or send a short streaming and tool test to your local engine. Open a previous run to compare the recorded settings. Review the JSON before sharing it. Local history holds ten reports. [How to interpret a partial report](adaptive-inference.md)

In **Work**, new browser profiles allow websites by default. To review each new site, choose **Plugins → Browser use → Work permissions → Ask first**. Disable Browser use when working offline. Mac app permissions are separate. The [signed Work checks](../website/public/assets/releases/v0.9.0/capture.json) cover permission guidance and refusal. They do not establish that the assistant can operate a Mac with permissions granted.

Choose a [use case](model-setup.md#pick-a-use-case) to see a sample task, context and expected trade-offs. For example, Read a codebase favors the first large prompt. Iterative coding on IQ1_S favors reuse while editing the same project. Changing cards does not start the server. Confirm the reviewed configuration to apply it. Editing the settings can remove the reference timing.

The IQ1_S Read a codebase preset checks its GPU locally at 32K. If the check cannot run, the vector path stays available. Open Software Update Settings… → What’s New… to review the installed highlights offline. Future announcements have a separate switch from downloads and daily checks.

The [optional MemoryLake-Agent-IQ1 weights](model-setup.md#choose-your-iq1-weights) keeps the original model available. The [installer report](../website/public/assets/releases/v0.9.0/weights.json) separates simulated 16 GB selection, a native launch and rollback. These are usability checks on a 96 GiB host with a 12 GiB engine limit. They establish neither a physical 16 GB result nor a new performance record.

## Historical measurements and design notes

The figures below retain their original workloads and software revisions. See the [Mac benchmark records](https://evonwork.vercel.app/#mac-runtimes) for the dated evidence.

**Release candidate 0.1.0 · Apple silicon · Client revision December 9, 2026**

In the original December 10 runtime comparison, the installed EvonInfer completed all 32 tickets at 12.00 correct jobs per minute. The fastest measured peer, nanoattention 0.3.77 with its cartridge cache enabled, completed 26/32 at 23.23. oMLX completed 28/32 at 11.67. The upstream nanoattention default with caching disabled delivered 3.24. These four profiles used the same target and draft files. [December Mac comparison](macos-agent-comparison.md) · [Case records](evidence/macos-agent-peers.json)

The optional M2 Max agent profile subsequently passed 64/64 matched tickets at 35.61 correct jobs/min, compared with 49/64 at 22.67 on the cache-enabled upstream. This is a source-profile result on the two-call CI workflow. [Performance acceptance and limits](performance-acceptance.md)

EvonInfer gives a developer a local workspace for testing an agent against a real model, inspecting a failed tool round trip and measuring what a change costs. On the local four-client CI workload, the installed service completed 32/32 tickets at 10.26 and 10.64 correct jobs per minute in two runs. The recorded stock v0.3.75 controls completed 25/32 at 3.50. The distributable product is a macOS client. The same screens work in a browser. The model server can be on the operator's Mac or at a separately configured HTTPS endpoint. [Installed measurements](evidence/production-agents.json) · [Final package repeat](evidence/production-agents-repeat.json)

![EvonInfer Playground after a two-turn CI tool exchange on the reference Mac](assets/server-refract.png)

EvonBot is the first-launch workspace for everyday tasks. It embeds the DeepSeek Harness session, file-tool, approval, plugin and automation interfaces. EvonInfer retains the API Playground, provisioning, key management, datasets, memory settings, hardware and per-call tracing. Both share the Refract design. The Work and Server switch preserves the active EvonBot editor and the last Server page. Server → Usage shows live connections and per-key requests, errors and token usage for a shared Mac. [EvonBot workflow](operator-guide.md#work-in-evonbot) · [Running EvonBot](assets/bot-refract.png) · [Running EvonInfer settings](assets/studio-settings.png)

Source operators on the 38-core, 96 GiB M2 Max can opt into a local Qwen4 compiler. On four matched four-client seeds, the embedded profile served 15.27 correct jobs per minute against 10.71 for the tuned default, with 32/32 passes in both arms. Removing the seed that triggered a default-worker recovery gave a 20.7% gain. The same candidate took longer to complete the single-client workload. The operator can switch profiles at service startup and inspect archive usage in request measurements. [Hardware-specific results and limitations](qualification.md#qwen4-on-the-38-core-m2-max)

## Audience and acceptance

| User | Job to complete | Observable success |
| --- | --- | --- |
| Developer trying the model | Open the client and run a small task | EvonInfer opens its Playground. A developer can send a message, return the bundled agent fixture and inspect each tool turn. The offline library also supplies graded cases. |
| Agent integrator | Point existing code or a harness at local inference | The official OpenAI client handles documented Chat and Responses operations. An isolated Pi session calls its real read tool and returns an unpredictable receipt. |
| Performance engineer | Explain a slowdown across turns or concurrent users | The run links cases to individual request IDs. Recorded calls expose queue, prompt preparation, decode, delivery and available cache counters. Hardware and memory belong to the selected server. |
| Evaluation owner | Share repeatable task definitions | Declarative custom datasets round-trip through JSON. Built-ins have source provenance and hashes. The ledger records tested case identities, outcomes, timing and configuration. |
| Maintainer | Review a change and make a release decision | Requirements have stable issue IDs and acceptance criteria. The release board records open quality and distribution gates. Each published measurement identifies the build, inputs and score. |

## Client experience

**Guided local inference.** Model setup compares 12 pinned weight packages, presents costs before confirmation and lets users prepare files on an external volume, launch Q4 or verify an existing engine. Installation completes with a streamed answer and a verified agent tool receipt. [Operator workflow](model-setup.md)

**First launch.** Open the app or browser console in EvonBot. Select **Server** to open Playground. Type a message, load a pinned GSM8K question, or try the two-turn CI tool example. The API inspector exposes the exact payload, cURL export, response events and correlated execution timeline. **API debug** accepts raw Chat Completions and Responses bodies. Connection settings accept a local endpoint or an HTTPS server and its key. The client tests the endpoint before saving the in-process connection. The companion prebuilt arm64 engine can serve existing weights or fetch the pinned checkpoints. It requires uv and avoids the native build toolchain. [Quick start](../README.md)

**First diagnostic.** Select **Datasets → Agent work orders → Run evaluation**. Set the case limit to one. The run view shows the outcome, case duration and individual API calls. Enable **Request traces** before the run for detailed timings. A final JSON mismatch and a backend HTTP failure have distinct outcomes. A local inference operator can correlate the failure with native memory and prefix data in **Hardware**. [API contract](api.md) · [Hardware screen](assets/studio-hardware.png)

![Raw Responses request and formatted reply for a bundled GSM8K question](assets/studio-api-debug.png)

**Managing evaluations.** Operators can search by name, filter by category, open the grading description, create a multi-case dataset, import or export JSON and remove a custom set. Built-in exercises are protected from modification. Runs can be cancelled between calls. Restart recovery marks abandoned evaluations interrupted. The sidebar adapts to narrow screens. [Evaluation guide](evaluation.md)

**Integrating agents.** The server accepts tool definitions, linked tool observations, greedy decoding and the documented streaming protocols. The Pi command creates an isolated provider configuration. Tool execution remains under the harness's permissions. SSE content follows validation of a completed native turn, which matters for interactive token display. [API and Pi guide](api.md)

## EvonWork controls

A persistent sidebar, one primary action per page and grouped settings serve the desktop window and responsive web client. The interface uses system typography, keyboard focus, a compact navigation panel, system dark appearance and a native macOS Settings menu. Press Command-Comma to open Settings. Access manages the endpoint, the local owner key and named inference-only application keys. Each application key is displayed once and can be revoked independently. Engine and Memory & cache show restart-scoped settings. Recording and idle model unloading take effect immediately. [Operator guide](operator-guide.md) · [Apple sidebar guidance](https://developer.apple.com/design/human-interface-guidelines/sidebars) · [Apple settings guidance](https://developer.apple.com/design/human-interface-guidelines/settings)

Request traces support a chronological list and swimlanes. Separate requests share an arrival-time axis. Selecting a request shows queue, input preparation, model execution, native prefill, native decode, recovery and response delivery where the engine measured them. Old journals retain their original precision. The hardware view distinguishes whole-host GPU use and the current engine's accounted footprint. Historical gauges from a previous server do not appear as current allocations.

![Request inspection with recorded queue, preparation, prefill and decode on the reference Mac](assets/studio-request.png)

## Included evaluation content

| Collection | Unit of success | Intended interpretation |
| --- | --- | --- |
| Agent work orders | Call the right function with the right ticket, then return precisely the supplied status and runtime receipt | Checks tool protocol and result fidelity. The receipt is generated for the run. |
| GSM8K | Reach the published numeric answer | Eight fixed questions provide a portable arithmetic smoke test. |
| Aider Python | Pass all tests for a complete exercise within the repair budget | Three Exercism exercises carry 68 individual tests in total. Grading requires explicit execution consent and a supported Mac grader. |
| Long-horizon ledger | Maintain ten successive states and pass the final handoff | Measures state tracking over two seeded businesses. Per-turn results localize errors. |

These collections establish reproducible integration and quality signals. Population-wide benchmark rankings require larger independent samples. The packaged inference server passed 4/4 tool tickets and 8/8 GSM8K questions with reasoning off. The installed operator build completed both ten-turn ledgers and 0/3 complete Aider exercises. Its per-exercise unit-test counts were 9/12, 21/25 and 15/31. Earlier builds completed one of two ledgers. Six separately sourced BFCL cases scored 1/6 on stock and 2/6 on the package. The package lost the one case that stock had passed. [Installed case grades](evidence/evoninfer-quality.json) · [Technical report](technical-report.md)

## Local ownership, safety and cost

The app includes its interface and fixtures. It leaves weights and inference ownership with the server. Each user owns a private local catalog. Remote credentials stay inside the client host. Recording starts disabled and can be enabled globally or for one API call. Metrics exclude prompt and answer text. Evaluation records may retain short answer excerpts. Code evaluation runs with restricted filesystem access, time, output and memory controls. [Security policy](../SECURITY.md)

On a new six-ticket four-client trial, the clean stock server completed four and the integration completed all six. CPU and GPU energy per correct ticket fell from 490.68 J to 150.70 J, 69.3% lower. The counters include host background activity. They exclude display, storage and other whole-system consumption. [Measured energy and outcomes](evidence/energy-agents.json) A dollar-per-task figure requires measured energy, local electricity pricing, hardware acquisition assumptions and duty cycle. This release makes no price or payback claim.

## Delivery and qualification

The local engineering package includes the arm64 application, disk image and prebuilt engine archive, browser client, Python CLI, bundled fixtures and source build. The local app uses an ad-hoc signature. Independently trusted public installation needs Developer ID signing, notarization and testing on another Mac. Qualification covers a real M2 Max, browser automation at desktop and phone widths, live SDK calls and an actual Pi tool execution. Real-user onboarding time, broader accessibility testing and independently replicated hardware results remain open.

The [requirements board](../project/STATUS.md) records owners by role, milestones, acceptance tests and outstanding work. [Release sign-off](../project/release.md) identifies the checks still required for public distribution.
