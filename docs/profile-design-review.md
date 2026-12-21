# Work and Server interaction review

Development build, 21 December 2026. The downloadable 0.9.0 installer has its own [setup instructions](model-setup.md#evonwork-090). The development screens below use a local test service. No reference speed or accuracy can be inferred from them.

## First useful action

A person with a working engine should be able to ask a question before learning about folders or models. A person without one needs a single path to a working engine. The owner of a running server needs to know which actions interrupt it.

| Step | What the person sees and controls | Guard or recovery |
| --- | --- | --- |
| Open Work | A blank conversation with editable suggestions when the server is ready. With no engine, start the saved model or set up this Mac. | Suggestions never submit. Opening a private chat never asks for a project directory. A remote endpoint needs its own connection. |
| Use files | A file-related draft highlights the folder action. Choose a trusted project to open a conversation there. | The hint can miss intent. The explicit folder control is always available on a new chat. Text alone grants no access. |
| Manage history | Model activity → Chat storage selects another local library for the next launch. | Keeps previous sessions in place. The optional check requires FileVault or encrypted APFS and rejects unavailable, public or replaced directories. This protects stored data at the volume level. It does not encrypt each message independently or migrate previous history. |
| Choose a scenario | Everyday work is selected. Coding, reading a repository, lightweight use and supported sharing presets have examples. | Go back without saving. Advanced exposes kernel, limits and download controls. |
| Review the Mac | Inspect the chip, total memory, engine limit, space outside the limit and bytes to download. | Change model or weights offers MemoryLake-Agent-IQ1 directly. This expert refit is experimental. Stock IQ1 remains a separate choice. |
| Save or prepare | Save settings without a transfer, or confirm the file operation. Reuse matching local files after verification. | An offline Mac with all files can start from review. Preparing another profile leaves the current engine alone. |
| Wait | Active connections, file and overall progress, recent network speed, time left and verification state. Pause or resume, or leave for Work. | The queue handles one package job at a time with parallel transfers. Matching jobs share a transfer. Pausing or cancelling a shared transfer affects everyone using it. Interrupted jobs can resume. Speed excludes reused bytes. Transfer time excludes verification and startup. |
| Files ready | An in-app notice and a macOS notification request lead back to Profiles. | System notification delivery depends on permissions. File verification never implicitly activates a profile. |
| Switch | Review both profiles and approve interruption. Wait up to two minutes for running requests to finish. | Recheck the engine identity and pinned files. Refuse unsafe handoffs. After a failed start, attempt to restart the previous verified configuration and report the result. |
| Verify and maintain | Streaming and a graded tool round trip produce a local report. Compare the last local checks, duplicate, edit or set a verified default. | No synthetic scores. Changing settings invalidates eligibility for default. Removing a profile leaves the current process, shared files and transfers intact. |

![Two test files sharing a three-connection download](assets/profile-download-preview.png)

The local test mirror sends two small files. The number of active transfers, progress for each file and estimated time update independently of the running engine.

## Investigate a slow request

Server opens on Overview. Returning from Work restores the last Server page in that window. Profiles manages local resources. Playground tests a real request. Evaluation is a separate task.

![Server Overview with a minute chart, eight connections split into three states, and links to live traces](assets/server-connections-preview.png)

Expand **How requests run**. In this [eight-connection example](assets/server-connections-narrow-preview.png), four requests are in progress and three are waiting. The remaining connection may be idle or serving a different request. A single client can open several connections. These example counts come from a local fixture.

The minute chart shows samples over time. The bar below it divides the latest connection count into mutually exclusive states. A queue in three samples could be a single long wait or several separate waits. It tells us neither the number of unique requests nor the time each request waited. Select **Watch live requests** to inspect the stage of each traced request. Opening this view leaves the recording setting unchanged. With recording off, only calls that opt in to tracing appear there.

**In progress** includes input processing. The [server](../src/evoninfer/api.py) marks a request as active after admission and before preparing the prompt. Even with all slots occupied the server might still be reading input. Check the [per-key counts](../src/evoninfer/usage.py) and individual timelines before increasing concurrency. More slots can require additional memory.

| Observation | Meaning | Next action |
| --- | --- | --- |
| Connections exceed requests in progress | A connection may be idle. | Use Usage to inspect activity for each key. |
| Repeated waiting samples | Work was queued at multiple observations. A brief burst can occur between samples. | Check active clients and the number of conversation slots before changing memory. |
| Critical system pressure | macOS is under pressure. The engine budget covers only part of the system. | Consider a lighter profile or close other applications. |
| Large prefix cache | The meter shows storage consumed. Hit rate and saved time require separate evidence. | Inspect Hardware & cache and compare request traces. |
| Short queue but long response | Waiting for a slot is only one possible delay. | Expand How requests run. Inspect input processing and generation separately in Request traces. |
| Missing readings or a restart | A local snapshot must match the engine instance. A new instance starts a fresh timeline. | Check Connection, then run Self-check. Copy a startup diagnostic for review before opening an issue. |

The minute chart retains at most twelve samples in window memory. No content, API keys or estimated intermediate values are stored in that chart. The console requests updates every five seconds while visible. Gaps are unknown. Hardware and prefix readings can have different collection times. A local chat can still use connected tools when explicitly invoked. Downloading weights, visiting a website and choosing a remote inference endpoint all cross the Mac's network boundary.

### When the chart goes away

- **No connections** is a measured zero. A sample needs a valid time, nonnegative whole counts and the same local engine identity as diagnostics.
- **Live activity unavailable** means the summary failed, the engine changed between reads, or counts were missing or inconsistent. Overview drops the old chart. Check the connection and owner key if the warning persists. If a separate memory refusal is available it remains visible.
- **Status unknown** means the console could not refresh the main snapshot. Overview hides the old readings and engine controls until a complete update arrives. **Check again** retries immediately. Recovery also runs automatically while the window is visible.

## Explain one request

Open **Server → Overview → Inspect request**. The overview shows the last recorded chat or Responses call on the selected EvonInfer endpoint. The timestamp matters. A saved call can come from an earlier engine or profile, and recording may now be off. Live capacity above it describes the running engine.

![Overview with separate queue, input and generation bars for a four-second fixture](assets/server-request-preview.png)

In this local test fixture, reading input took 2.8 seconds of a four-second request. All three bars use the same elapsed-time scale. Some phases overlap and other work also contributes to elapsed time. The interface highlights a stage only when all three timings exist and one stage uniquely accounts for at least half the elapsed time. The hint suggests a check. A single slow call cannot establish a persistent bottleneck.

| What happened | Where to look next |
| --- | --- |
| Requests waited for a slot | Check the minute chart and **Usage by key**. An idle connection consumes no generation slot. |
| Reading took most of the time | Open **Inspect request**. Compare reused input with newly processed tokens across turns. Changing the start of a prompt can prevent reuse. |
| Generation took most of the time | Compare output length and decode speed. Inspect draft acceptance and the execution timeline before changing the profile. |
| The call failed | Read the recorded error code. The overview links queue, memory, context, disconnect and structured output failures to the corresponding screen. |
| History is unavailable | Check the connection and owner key. Refresh **Request traces**. A failed history read leaves the rest of the console usable. |

![Request inspection with input reuse, draft acceptance and an execution timeline](assets/server-cache-preview.png)

The fixture reused 3,072 of 4,096 input tokens and accepted 30 of 40 draft proposals. Both fractions happen to equal 75% and have different denominators. Neither measures elapsed time saved. The first bar requires input counts that add up. The second requires at least one proposal and a valid acceptance count. Missing or inconsistent counters produce no ratio. Expand **Native counters** for the underlying readings. These examples illustrate the UI only and carry no performance claim.

## Find the source of shared-server errors

Open **Usage by key** from Overview. When requests are waiting, **Active clients** opens the same view. A count of today's errors opens **Today** directly. High memory pressure takes priority and links to Profiles.

![Seven days of local test traffic with December 20 selected and an HTTP 429 record available for inspection](assets/server-usage-preview.png)

This development example uses test credentials. On December 20 UTC the chart shows 14 completed calls. Eleven succeeded, two returned HTTP errors on authenticated requests, and one failed authorization. The Family laptop key had two errors in six requests. The recorded 429 is a server-wide event in the same period. There is no evidence linking it to that key.

| Question | What to inspect |
| --- | --- |
| Is another user waiting now? | The top counts are live. The whole-period table shows open connections, requests in progress and queues for each key. One key can serve multiple users. |
| When did errors appear? | Choose 7 or 30 days. Select a daily bar with the pointer or keyboard. The table now covers that UTC day only. **All days** restores the period. The last request time is shown in the Mac's local time. |
| What went wrong? | Check which key had the most errors and inspect up to three recent recorded errors from that period across all keys. Open an HTTP status for its timeline and recovery guidance. An unauthorized call has no verified key. Check the calling app's credentials. |
| Why are some errors missing from traces? | Usage totals count completed API calls even when request recording is off. The available history can be shorter than the selected period. Traces omit credential identity. No new prompt or credential capture is required. |
| What if the server lacks daily data? | Keep the period table. Show the graph only when the UTC buckets and per-key counts reconcile with the period. |

[See the narrow layout](assets/server-usage-narrow-preview.png). The [usage tests](../tests/test_usage.py) cover the UTC boundary, empty dates, denied calls, key privacy and owner access. The [interaction tests](../tests/test_console_layout.py) check keyboard inspection, day selection, error details, a missing trace, inconsistent totals and return to the full period.

## Verification and remaining release work

- [Profile tests](../tests/test_profiles.py) exercise simulated 16, 32, 64 and 96 GiB recommendations, simultaneous edits, stale reviews, a real local HTTP transfer with pause and resume during a chat request, a busy response, and a simulated failed startup with restoration.
- [UI tests](../tests/test_setup_browser.py) cover desktop and narrow layouts, assisted setup, experimental weights, deletion, file progress, completion events, missing measurements, populated capacity meters and diagnostic navigation. [Work tests](../tests/test_bot.py) use the bundled harness and a test engine to read a temporary receipt and restore a conversation.
- [Request inspection tests](../tests/test_console_layout.py) exercise a wide Chromium view and narrow WebKit view, missing readings, inconsistent counters, a context error with a link to Profiles and loss and recovery of the history endpoint.
- For signed distribution, repeat on the final stapled image. Verify notification delivery with macOS permissions both allowed and denied, reopen from a notification, switch under sustained traffic, recover after interruption, and check a full-sized transfer and an encrypted removable volume. Keep physical low-memory performance qualification separate from these functional checks.

## Explain a memory refusal

The server process can answer a health check even when it refuses inference. A blocked engine now shows **Requests blocked** in the Server toolbar and Overview, ahead of a previous self-check result. **Memory details** leads to the latest readings and **Review profiles** opens the lighter options. A failed startup check on an unloaded worker and critical system pressure each have their own guidance.

![Test fixture showing a 13 GiB peak above a 12 GiB limit, with just 1 GiB in use after the worker stopped](assets/server-memory-blocked-preview.png)

In this simulated fault, the last startup check counted 2 GiB already in use and 11 GiB to start. The engine would exceed the limit by 1 GiB. Current use can fall after the worker stops. Session peak and the last check are independent records. The engine limit does not reserve physical memory, and the difference between usage and limit cannot predict the next request's memory needs.

[View the recovered narrow layout](assets/server-memory-narrow-preview.png). Expand the reuse explanation to compare conversation state, in-memory prefixes and SSD prefixes. The counters may overlap. **Inspect requests** leads to individual traces for evidence of reuse. An empty meter with a measured zero, a disabled cache and an unavailable reading have distinct labels. Refresh keeps the explanation open.

The [browser checks](../tests/test_setup_browser.py) inject diagnostics for a blocked engine, an unsuccessful startup check, recovery, critical pressure and an external connection. The example readings above are UI fixtures. No physical 16 GB qualification or installer test is implied.
