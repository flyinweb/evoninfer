# Operating EvonInfer

## Set up a Mac with 16 GB of total memory

Open **Server → Model setup** and review the detected Mac, the engine limit and the amount left for macOS. On Apple silicon with the bundled disk-backed reader, choose **GGUF UD-IQ1_S**, **Prepare and start**, **Automatic**, and one conversation. An engine budget of zero uses the hardware default. On a 16 GB Mac that is **12 GiB for the engine and 4 GiB for macOS and other applications**. Automatic supports up to 16,384 tokens. For a larger repository, see the [experimental 32K choices and memory requirements](model-setup.md#pick-a-use-case).

The two pinned weight files use **19.81 GiB of storage**. On compatible GPUs, the Metal reader uses a bounded Splash cache to fetch embedding rows from SSD. The CPU fallback maps the quantized files and loads rows on demand. This profile uses target-only decoding. The wizard verifies a complete streamed answer and a fresh graded tool result before marking the engine ready. Precision and SSD speed affect results on larger tasks. The memory limit covers both the API and worker, including resident mapped pages.

The complete Mac installer requires Apple silicon and macOS 15 or later. The standalone CPU reader runs from macOS 13.3. Computer use requires macOS 14.0 or later. The private Lightpanda browser requires macOS 15.8.3 or later. Each supported plugin appears in ordinary Work conversations.


## Move between Work and Server

The two controls in the upper left stay in place throughout EvonWork.
Choose **Work** to chat with EvonBot and work with files. Choose **Server**
to run a model, manage keys or inspect requests. Returning to Work restores
the open conversation and its draft. Returning to Server opens the last
section you visited in that window.

The first-visit guide lets you open either workspace or choose **Skip**.
On Mac, press **⌘1** for Work or **⌘2** for Server. Replay the introduction
from **Help → Work and Server Guide**. In the browser, use the guide button
in Work or **Server → Quick start → Workspace guide**.

## Choose a local model configuration

Open **Model setup**, choose an action and review the pinned files before confirming. A running service can be tested in place. [Setup, storage choices and recovery](model-setup.md)

## Start and connect

Open the macOS client or run `evoninfer console` for the same workspace in a browser. Use **Settings → Access** to choose an endpoint. The default local API is `http://127.0.0.1:18767/v1`. Multiple clients can share one model server. The first managed server acquires the model's host-wide ownership lock before loading the tokenizer or any weight. A second server reports the collision even if it uses another port or state directory.

<a id="work-in-bot"></a>

## Work in EvonBot

Use **Server → Model setup** for a local model or **Server → Connection** for an existing endpoint. Select **Work**, choose an existing working folder or leave the field empty for a private one, then select **Open workspace**. The first launch introduces EvonBot’s file access and preview status. A DeepSeek account and global Node installation are optional when using EvonInfer's inference connection.

Start a **New Session** and enter your message. For the bundled Qwen model, Work chooses **Workspace essentials** below 32,768 tokens and **Standard mode** at larger windows. Essentials supports chat, workspace file operations and the available Browser use and Computer use plugins. Choose **Standard mode** for shell commands and the full tool catalog, or **Chat** for conversation. You can choose a preset before the first message. Saved threads keep their preset.

Ask about a file in the chosen folder and follow up in the same thread. Expand the completed step to inspect the tool result, or switch to **Trajectory**. Use the EvonBot sidebar to reopen conversations, add workspaces, manage plugins and open automation tasks. **Workspace Write** applies the upstream approval policy. Review requested actions in the agent UI. Starting an upstream plugin or enabling another provider can require its own credentials or dependencies.

Switch to **Server** while the agent works and back to **Work** to continue with your draft. Server reopens the last page you visited in that window. On macOS the switch lives in the window title bar. Harness saves completed conversations in the private EvonWork library. **Model activity** displays the model, request IDs, HTTP status, completion outcome and wall time for up to 40 recent calls in memory. A local Qwen **History summary** entry identifies automatic or manual conversation compaction. Its outcome describes the summary request only. Check the following model call for the answer to your task. This list contains no conversation text. An empty or interrupted reply has its own outcome. Turn off **Record timings for this workspace** to clear that list. **Server → Settings → Recording** separately controls the engine's persistent trace journal.

If you change the inference connection, **Reconnect workspace** starts the agent with the selected endpoint and retains its saved conversations. Reconnecting ends active agent tasks. The desktop app includes the standalone runtime and native helpers. In a source checkout, use `uv run --locked --extra bot evoninfer console`. Optional Office conversion resources are separate upstream downloads. [DeepSeek Harness runtime](https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.2/python/sdk-runtime/README.md)

### Use websites and Mac apps

In a regular **Work** conversation, ask “Open https://example.org and read the title.” **Browser use** starts a private local browser. Open **Plugins → Browser use → Work permissions** to choose a policy.

- **All websites** is the default for new profiles. Work can open HTTP and HTTPS sites, follow redirects and fill forms without asking about each site. The browser shares its session across visits in this task. Closing it or leaving it idle for ten minutes clears the session.
- **Ask first** asks before visiting each new origin. Choose **Add website** to remember an address on this Mac. A port or subdomain can have its own permission. After a refusal, **Review website** fills the address for review. You must save the change and ask Work to retry. Saved rules survive switching modes. Profiles with existing website rules start in Ask first.

Websites receive requests and can load resources from other domains. Disable Browser use in Plugins for offline work. This switch is independent of workspace file permissions.

For a signed-in tab, ask “Read the current tab in Safari.” **Computer use** operates the named app without importing its cookies. In **Work permissions → Mac apps and signed-in tabs**, select **Request** beside **Accessibility** for app control or **Screen Recording** for screenshots. Only the selected permission is requested. If macOS has already recorded a choice, use **Open Settings** and enable **EvonWork Computer Use**. Follow any restart instruction and return to Work to refresh the status. Existing grants for the older DSH helper do not transfer to the new app identity.

Review or revoke access to individual apps in **Plugins → Computer use**. Work enables bundled plugins once on first launch or upgrade and retains subsequent choices. The private browser requires Apple silicon and macOS 15.8.3 or later.

The helper operates on the Mac hosting Work. Page and app observations go to the inference server selected in Server. The bundled text Qwen model uses accessible controls and text. Canvas-only visual tasks need a vision-capable configuration.

Both adapters are included in the Apple silicon client. A source console can reuse the installed client’s plugin bundle by setting `EVONINFER_BOT_RUNTIME` to the absolute path of `EvonWork.app/Contents/Resources/harness/evonbot` before running `uv run --locked --extra bot evoninfer console`. [Lightpanda 1.0.8](https://github.com/lightpanda-io/browser/releases/tag/1.0.8) · [Computer Use provider](https://github.com/deepseek-ai/deepseek-harness/tree/dsh-v0.2.2-rc.2/packages/experimental/cua-macos)

## Use the Playground

Playground opens the current conversation for the selected inference server. Type a message or load **GSM8K**, **Code** or **Agent tool**. Choose **Send request** or press Command-Enter. Replies appear as the model generates text. The transcript shows each message and tool result in order. Follow-ups include the completed message history. Refreshing, reopening the client or switching back to this server restores the saved conversation. **New session** starts an empty conversation with a new model session ID.

Open **EvonWork.app** after updating the desktop client. If a previous version still owns the agent workspace, finish its active tasks and choose **Reopen workspace** in the new client. Saved conversations stay in the same local library.

Choose **Inspector** to show or hide the API panel. It starts beside the conversation in wide windows and opens on demand in narrow windows. **Option-Command-0** on Mac or **Ctrl-Alt-0** in a browser toggles it. The desktop title bar also has navigation and inspector buttons. **Settings → Appearance** controls workspace transparency. The dark Refract palette is the default. Choose Dark, Light or Follow system. Drag the inspector handle to move it, use the arrow keys for fine placement, and press Home to restore its position. [Playground screenshots](design/README.md)

For a two-turn agent example, send the **Agent tool** preset. When the model calls `read_ci_run` for `Q-104`, choose **Return fixture result** to return a local sample receipt. The second answer comes from a separate model call with its own request ID. The control never executes generated commands. Click **GSM8K** again to cycle through the bundled questions. Individual text and numeric dataset cases also offer **Open prompt in Playground**.

Open **Request options** to choose the endpoint, model ID, output limit, reasoning effort, output format, system instructions, streaming and this request's trace switch. **API debug** accepts an editable OpenAI JSON body. Its endpoint selector chooses the route. The exact body controls streaming and model parameters in this mode.

**API inspector** can show the draft or any of the last twelve requests in this window. **Copy cURL** exports the selected body with a shell environment variable for the key. **Response** shows JSON or received SSE frames. **Trace** shows the record with the same request ID, including available queue, prefill, decode and delivery phases. For a JSON reply, **Show raw** and **Show formatted** switch between wire text and a readable representation. **Copy body** always copies the original text. External servers may omit EvonInfer tracing. **Stop receiving** disconnects the client. The server can finish an already running native turn. Tool calls and JSON answers appear after validation. Interrupted turns stay visible and are excluded from follow-up context. The raw inspector and reasoning display last for the current window. Browser wall time includes transport and differs from native decode time.

## Manage credentials

Open **Settings → Access → Application keys**. Enter a name such as “Pi on this Mac”, choose **Generate key**, and copy the secret before closing the sheet. Configure the client with this key and the API base URL. It can list models and send inference requests. The console shows each key's creation time and last use. **Revoke** removes that key's access to subsequent requests. Issued tokens have 256 bits of randomness. The database stores their SHA-256 digests. Restore access after losing a key by generating another.

The separate owner key authorizes diagnostics, request history, model unloading and credential management. An authenticated local console can copy it or change it. Changing it requires updating clients that used the owner credential. An explicit environment key is managed by the environment. Ordinary settings responses never return a secret. The authenticated creation response displays the new application key once. A remote connection uses a separately supplied credential held by that client process.

## See who is using the server

In **Server → Usage**, the owner can see open API connections, requests waiting for the model, and requests currently using it. Live counts refresh every five seconds while the page is visible. A single device can open several TCP connections. With a sharing proxy, the counts describe connections reaching the engine.

Choose **Today**, **7 days**, or **30 days** for completed requests, errors, input and output tokens, and each key's most recent request in that period. Calls to the public model endpoints are counted, including model discovery, streamed replies and failures. Requests with invalid credentials have a separate total. Management polling is excluded. Totals persist across restarts and start accumulating with the first version that supports usage. Daily buckets use UTC. The counters work with request tracing turned off and store only key IDs, display names, counts and times.

Choose **Manage keys** on the server Mac. Issue a named application key for each person or device you want to distinguish, such as `Family laptop` and `Home tablet`. Calls made with a shared key appear together. Revoked keys retain their historical totals for the selected period. An owner can also read the same JSON at `GET /evoninfer/usage/7` with the owner bearer credential.

## Set a memory budget

In **Server**, the toolbar shows **Restart engine** for a running local server and **Start engine** when it is offline. Starting reuses the last verified local model when all required files are available. First-time setup opens the model review.

Open **Settings → Memory & cache**. Values are in MiB. **Save settings** stores the desired profile atomically. A second open window cannot overwrite a newer revision. Choose **Save and restart** to apply changes now, or **Restart engine** to restart the local engine with the saved profile. The control verifies the running context and keeps the model's ownership lock. An active inference request or an unavailable port produces an error and keeps the current engine available. After changing the context or connection, reopen EvonBot when prompted to use the new settings with your saved conversations.

**Settings → Engine** shows the running context separately from the next-start value. On Apple silicon, the automatic context is 65,536 tokens with at least 96 GiB of RAM and 72 GiB of engine and Metal budget. The next tier uses 32,768 tokens with at least 64 GiB of RAM and 48 GiB of budget. Other configurations default to 16,384. Saved windows and explicit launch options take precedence.

The tokenizer counts system instructions, tool schemas, workspace instructions, conversation history and the new message. A 12,112-token prompt plus a 4,096-token reply needs 16,208 tokens. An 8,192-token engine cannot prefill that prompt. For an existing thread, increase **Context window**, select **Save and restart**, then **Reopen workspace** when prompted. Check **Running context** before retrying. Work can reduce the reply allowance when the prompt fits.

For the bundled Q4 target, one independent sequence needs about 330 MiB of context-dependent state at 8,192 tokens, 660 MiB at 16,384, 1.29 GiB at 32,768 and 2.58 GiB at 65,536 when filled. The ten full-attention layers store FP32 keys and values and a compressed key index. Weights, recurrent state, scratch buffers, the draft and prefix snapshots add separate costs. Use **Server → Overview** to observe total memory under your own workload.

With DFlash2 off, the native engine has one resident conversation slot. Requests from different conversations share it in sequence and rebuild their own prompt state when ownership changes. With DFlash2 on, additional resident slots and reusable prefix checkpoints are available within the memory budget.

| Setting | Automatic or default | What it controls |
| --- | --- | --- |
| Total engine budget | 75% of physical RAM, 72 GiB on a 96 GiB Mac | The API's physical footprint plus the larger of the native worker's charged footprint and its latest Metal allocation. |
| Metal buffer budget | Device recommendation bounded by remaining engine budget | Each model allocation and checkpoint mapping is checked before creation. Required weights that exceed a configured limit cannot be loaded. |
| Hot prefix cache | Adaptive, up to 12 GiB | Memory for reusable exact prefixes. This is a component of the overall budget. |
| Disk prefix cache | 12 GiB | Worker-lifetime temporary storage. Zero disables it. |
| First checkpoint | 2,048 tokens | Optional 256, 512 or 1,024 token root for a short shared catalog. |
| Unload when idle | 900 seconds | Releases the model after the idle interval. Zero keeps it resident. **Unload model** releases an idle worker immediately. |

The controller samples every 250 ms. A transient allocation can cross the total threshold between observations. On a breach the controller stops the worker and protects the API against repeated reloads. Adjust the saved budget and restart the engine to recover. Critical system pressure prevents new generations and can release an idle worker. CPU, display and other applications also use the Mac's physical memory. The engine budget covers this server and its worker.

**Hardware & cache** shows the whole-host GPU counter separately from the EvonInfer memory account. Swap is system-wide and may remain high after a model is unloaded. A stale sample from an earlier worker is excluded from live native readings. A process-exit watcher reclaims the child on forced controller exit. A graceful shutdown stops admission, cancels in-flight native work and reaps the child. Closing only the desktop client leaves a separately started API available.

## Follow one request

Open **Request traces**, turn on **Record API calls**, then run one case. Switch between **List** and **Swimlanes**. The latter aligns up to twelve recent requests on a common time axis. Select one to inspect the queue, preparation, model interval, native prefill and decode, recovery, first public event, and delivery when recorded. The containing model interval can overlap its child phases. Historical records show the measurements available at capture. A named application key can set the per-request trace header. Reading the resulting journal requires the owner credential. [API contract](api.md)

Use **⌘,** to open Settings, Tab to move between controls, and Escape to dismiss a sheet. The responsive sidebar collapses on small displays. The same appearance preference applies in the browser and native workspace. [Apple Human Interface Guidelines](https://developer.apple.com/design/human-interface-guidelines/settings)
