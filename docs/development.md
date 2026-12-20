# Build, test and release

## Local development

EvonWork and its SDK tests require Python 3.11+ on macOS or Linux. Install [uv](https://docs.astral.sh/uv/) and use `uv sync --locked`. Run `uv run --locked --extra bot evoninfer console` for both web workspaces. The server and code grader require Apple silicon macOS for the validated release configuration. On other systems EvonWork can connect to a remote inference server using its HTTPS endpoint and dedicated key.

Install Apple Command Line Tools, Rust with Cargo, Zig 0.17.0 and Lean 4.35.0 with Lake. Verify `zig version`, `lake --version`, `cargo --version` and `xcrun --show-sdk-path`. The Lean toolchain is pinned in `native/nanoattention/proofs/lean-toolchain`. With elan, run `elan toolchain install leanprover/lean4:v4.35.0`. Add the executables to PATH before building. [Zig downloads](https://ziglang.org/download/) · [Rust](https://rustup.rs/) · [Lean installation](https://lean-lang.org/install/)

```sh
make setup
make native
uv run --locked --extra inference evoninfer doctor
uv run --locked --extra inference evoninfer models fetch
uv run --locked --extra inference evoninfer serve
```

`make native` builds the Rust static and dynamic libraries, links the static queue policy into the native engine, compiles the Metal host and checks Lean-generated bindings. `EVONINFER_BUILD` can override the artifact directory. The checked-in configuration pins the model repositories and revisions. Download size, available unified memory and Metal headroom affect usable context and resident slots.

## Validation commands

| Gate | Command |
| --- | --- |
| Offline fixture integrity | `uv run --locked evoninfer selftest` |
| API, scheduling, schema, persistence and grading | `make test` |
| Web workflows, agent sessions and mobile layout | `uv run playwright install chromium` then `uv run --locked --extra bot pytest -m browser` |
| Native WebKit workspace and isolated navigation | On macOS run `uv run --locked --extra bot pytest tests/test_bot.py -k webkit` |
| EvonBot file tool, local Qwen and conversation recovery | Start the model service, install Chromium, then run `uv run --locked --extra bot python scripts/verify_bot.py --output bot-result.json` |
| Two visible replies in one EvonBot thread | Run the same verifier with `--scenario chat` for direct Q&A or `--scenario agent-chat` for the default Standard preset |
| Code style | `make lint` |
| Native Rust, Lean, Metal and kernel reference suite | `make native-test` |
| Real SDK, Pi and prefix parity | `uv run --locked --extra inference python scripts/verify_live.py --pi --prefix --output live.json` |
| Matched performance trials | `uv run --locked --extra inference python scripts/compare_local.py --stock-checkout PATH --stock-binary PATH --output paired.json` |
| Traceability and package audit | `make verify` |

The SDK and suite exporters accept `--binary PATH` to fingerprint an operator-supplied local reference. A remote URL by itself cannot establish the running executable's identity.

The browser suite accepts `CHROMIUM_PATH` for an existing local browser. The live prefix check also needs `NANO_TARGET_DIR` or the pinned target in the default model directory. The Pi check expects `pi` on PATH. The performance harness runs one native process at a time and alternates stock/fused order across two seeds. Use an otherwise idle Mac for performance runs. Full upstream kernel findings on the tested GPU are recorded in the [technical report](technical-report.md).

## Configuration

| Setting | Default | Purpose |
| --- | --- | --- |
| `EVONINFER_HOME` | `~/.evoninfer` | Owner-only state and local API credential |
| `EVONINFER_API_URL` | Last local endpoint, then `http://127.0.0.1:18767/v1` | Client target |
| `EVONINFER_API_KEY` | Generated local secret | Explicit server or remote credential |
| `serve --qwen4-m2max-bundle DIRECTORY` | Off | Load a locally compiled Qwen4/DFlash2 profile for the 38-core, 96 GiB M2 Max. [Build and inspect a profile](qwen4-m2max.md) |
| `NANO_TARGET_DIR` / `NANO_DRAFT_DIR` | Pinned models under the state directory | Existing checkpoint directories |
| `serve --total-mib` | 0, automatic | Budget for the API and native worker. Automatic uses 75% of installed RAM, 72 GiB on the 96 GiB reference host. |
| `serve --metal-limit-mib` / `EVONINFER_METAL_LIMIT_MIB` | 0, automatic | Model buffer allocation ceiling subordinate to the device working-set recommendation and the engine budget. |
| `serve --idle-seconds` | 900 | Unload after 15 idle minutes by default. Zero keeps the model resident. |
| `NANO_PREFIX_HOT_MIB` | Adaptive, up to 12 GiB by default | Hot prefix budget, configurable up to 64 GiB |
| `serve --prefix-first-tokens` / `NANO_PREFIX_FIRST_TOKENS` | 2,048 | First exact prefix checkpoint. Choose 256, 512, 1,024 or 2,048 tokens. Later checkpoints fall on multiples of 2,048. |
| `NANO_PREFIX_DISK_MIB` | 12,288 | APFS prefix budget, 0 disables the disk tier, maximum 65,536 MiB |
| `serve --slots` | 8 | Maximum resident conversation owners, within native headroom |
| `serve --context` / `--max-tokens` | 16,384, 32,768 or 65,536 / 4,096 | Hardware- and budget-dependent context, with a separate output cap. [Context sizing](operator-guide.md#set-a-memory-budget) |
| `console --allow-code-tests` | Off | Authorize bundled code grading for the session |

## Portable engine distribution

`make engine-package` assembles the arm64 Metal executable, native admission library, locked Python project and license notices. Extract the archive and run `./evoninfer selftest`, `./evoninfer models fetch` and `./evoninfer serve`. The launcher uses uv to provision Python dependencies on first use. An operator with the prebuilt archive can serve locally without compiling Zig, Rust or Lean. `SHA256SUMS` covers every runtime file in the extracted folder.

`make reports` renders the English product and technical reports as searchable PDFs in `dist/reports`. The technical PDF includes the release qualification tables.

Run `make desktop-toolbar-test` in a signed-in macOS session to exercise both AppKit toolbar actions against a real WebKit view. The test uses a local HTML fixture.

To verify the EvonBot integration with a local test backend, install Chromium with `uv run playwright install chromium` and run `uv run --locked --extra bot pytest tests/test_bot.py`. On macOS this also compiles a small AppKit driver that opens the full Harness workspace inside WebKit. To measure an already-running Qwen engine, run `uv run --locked --extra bot python scripts/verify_bot.py --output bot-result.json`. The live test creates a temporary workspace, writes an unpredictable receipt, asks the agent to read it and checks the conversation after a mode change and reload.

## Desktop distribution

Install Node.js/npm and Cargo, then run `make desktop` on an Apple silicon Mac. The build freezes the local client host, verifies the data manifest, uses the locked npm and Cargo inputs, builds a Tauri application, signs it locally, creates a drag-to-Applications disk image and verifies the image checksum. The `dist` directory contains the app, image and SHA-256 file. The client bundles its EvonWork host, UI, font, fixtures, the pinned Harness plugins, standalone Node and native helpers, compiled local engine, CPython 3.12.13 and the hash-locked inference wheels. Signed distributions automatically build the portable arm64 engine under `.build/portable`, overriding developer output paths for packaging. Before signing, the builder compares the staged worker and inferd library with the SHA-256 digests of those fresh outputs. To use the same target for an ad hoc build, run `python scripts/build_native.py --portable` and set `EVONINFER_BUILD="$PWD/.build/portable"` when building the desktop app. Runtime downloads happen on the build machine. The installed wizard can reuse model files offline or download weights after confirmation. A separate engine archive remains available for background service. [Model setup](model-setup.md)

For a public release, sign the application and nested executable with the maintainer's Developer ID, enable the hardened runtime, notarize the distribution and staple the ticket. Test on a second clean Mac. Credentials and release authority stay with the maintainer. [Tauri macOS distribution](https://v2.tauri.app/distribute/macos-application-bundle/)

## Common failures

| Symptom | Action |
| --- | --- |
| Dashboard asks to open a workspace | Launch the desktop app or run `evoninfer open --port PORT` for a running EvonWork web client. |
| Connection test returns 401 | Use the selected server's own key. Check the `/v1` URL and restart EvonWork after changing a credential supplied by the environment. |
| Console or API port is already occupied | Select `--port` on the affected command. The desktop host picks an ephemeral port. |
| GPU counters show dashes | Complete one generation and refresh diagnostics. External OpenAI-compatible endpoints may expose only models. |
| Model files or native components are missing | Run `evoninfer doctor`, verify paths, and build or fetch the indicated component. |
| Queue returns 429 | Respect Retry-After and reduce simultaneous active clients. |
| Code grading unavailable in desktop | Enable code tests for the session and verify the signed app contains its bundled Python runtime. |
| A result stopped early | Inspect HTTP status, output cap, end condition and per-case traces. Interrupted runs remain visible in the journal. |

## Upgrading an earlier local build

The desktop application is **EvonWork**. Its workspaces are **EvonBot** and **EvonInfer**. The Python package and command are named `evoninfer`. Existing `nanoagent` commands remain available. A new installation creates `~/.evoninfer`. If the older `~/.nanoagent` directory already exists and the new directory is absent, EvonInfer opens the old directory in place. This preserves datasets, runs, credentials, Pi settings and downloaded weights. Set `EVONINFER_HOME` to select a different private directory.

The original `NANOAGENT_HOME`, `NANOAGENT_API_URL`, `NANOAGENT_BUILD` and `NANOATTENTION_API_KEY` environment variables remain supported. Explicit EvonInfer settings take priority. The checkpoint and cache settings used by the native runtime retain their documented names.

For direct distribution, store notarization credentials with Apple's `notarytool` in the maintainer's keychain. Supply the certificate selector and keychain profile name to the build. The builder signs the frozen Python dependencies, bundled engine, helpers, V8 process and app. The builder starts the sealed Python host, checks its bundled fixtures and opens an actual offline EvonBot web session. It signs the Bot’s native addons with the same Developer ID as Node and keeps macOS library validation enabled. The builder then signs, submits, staples and assesses the disk image. It writes the accepted image and its post-stapling checksum under `dist/distribution`. Development builds use `make desktop`. [Apple notarization](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution) · [PyInstaller code signing](https://pyinstaller.org/en/stable/feature-notes.html#macos-binary-code-signing)

```sh
uv run --locked --group desktop python scripts/build_desktop.py --developer-id auto --notary-profile evonwork
```

To verify a release on a fresh Apple silicon Mac, upload the stapled disk image to a draft GitHub release. Open the **Native Metal qualification** workflow and enter the asset ID and its post-stapling SHA-256. The hosted macOS job checks the download, Gatekeeper and the notarization ticket, mounts the image read-only and starts both bundled runtimes. Leave both inputs empty to run the existing inference qualification on the Metal host.

### Desktop software updates and availability

Signed Mac distributions include Sparkle 2.10.1. Use **EvonWork → Check for Updates…** for a manual check and **Software Update Settings…** to change daily checks and background downloads. A verified background download waits for normal app termination. Let running tasks finish before choosing Quit or explicitly choosing Install and Relaunch in a manual update. The update replaces the application bundle. Workspaces, user settings, credentials, model weights and caches are stored outside it. A Mac with no internet can use its installed build and existing local weights.

The native window supervises a single local console child. An unexpected exit triggers retries after 1, 3 and 10 seconds. Two minutes of healthy service resets the retry budget. After repeated failures, choose **View → Retry Local Service**. A new host issues its own loopback session ticket. Check the persisted conversation before resuming any interrupted task. Tool calls are never automatically replayed.

The Sparkle SDK is verified against its pinned release SHA-256. Distribution builds sign the nested updater and ship its license. Give each release a unique, increasing build number in `scripts/desktop_updates.py`. Generate the signed feed from the final stapled disk image with `python scripts/desktop_updates.py dist/distribution/EvonWork-VERSION-arm64.dmg`. Use the existing release signing key in the macOS Keychain. Publish the feed at its configured HTTPS address only after the signed disk image is publicly available. The signed feed and enclosure are verified before installation. Preview 1 users must install an updater-enabled DMG once.

The website release runbook in [the website README](../website/README.md) checks the signed installer’s usability, verifies its GitHub Release and checks the public deployment. Performance studies have a separate evidence workflow.

## Run a shared Mac server

Open **Server → Settings → Engine → Run Server in the background** on the host Mac. The switch applies on the next start. Use **Start Server** in the macOS menu bar. A first start without verified weights opens Model setup. Closing the window keeps the menu available, and quitting EvonWork leaves a managed API running. macOS starts the service in the signed-in user's session at login and retries an unexpected exit with a ten-second throttle. An intentional stop removes the login job until the next start. Switching the setting off stops a managed server. Foreground operation is the initial setting.

The menu shows live connections, generating and queued requests, engine memory, today's requests and input/output tokens, and the most active key names. Open the full Usage view for all keys. Daily totals use UTC. Polling the menu is excluded from usage. The idle weight unload preference still applies while the API is available.

From an installed engine or a provisioned source environment:

```sh
evoninfer serve --background --agent-profile throughput
evoninfer service status
evoninfer service stop
evoninfer service start
evoninfer service disable
```

Select **Agent throughput** in Model setup with the Q4 target and DFlash2 to enable the shipped target-verified proposals and scoped prefix reuse. Standard is the default. Managed and foreground runs use the same model lease, bearer keys and loopback binding. A busy engine refuses a manual stop. An in-flight request may fail after a crash; its caller decides whether to retry. Interrupting the service never automatically replays an agent tool call.

### Qualify Work automation

With a staged or installed harness on an Apple silicon Mac running macOS 15.8.3 or later, run `harness/bin/node scripts/check_work_browser.mjs harness`, replacing both harness paths with the actual directory. The test uses local HTTP fixtures and fresh browser state.

After 0.5.0, start from a new profile. Verify that **All websites** is selected and that a cross-origin link and redirect both work without prompting. Switch to **Ask first** before the consent tests. For the 0.5.0 harness, pass `--ask-only`. Run `scripts/build_mac_icons.sh` after changing the icon source in `desktop/evonwork.png`. Verify that Settings reports the build number from the mounted application.

Run `scripts/capture_mac_release.py` with the signed image. Use both defaults, Workspace essentials with 8,192 tokens and no draft and Standard mode with 65,536 tokens and DFlash2. Verify that the bundled profiles disable the independent HTTP fetch tool. Check the session ledger for both browser_open calls. The local site issues a random receipt after one valid form submission. Reject any traffic before consent, missing receipts, leaked tool markup and duplicate submissions. A second site issues a separate reference. Work must read it with a saved grant, remove that grant, request access again and send zero requests when refused.

Standard mode can advertise many tools while its preset overrides the deployment prompt. The gateway narrows explicit automation requests to enabled tools and keeps file tools available. Ordinary coding requests retain their existing tool catalog. Keep the form prompt in natural language so this test catches a routing regression. A visible answer alone is insufficient evidence of a browser visit.

The Computer use plugin must already be enabled. The check reads the signed provider's macOS status, opens the permission panel and verifies the result of one Calculator request against the tool call ID. A locked session returns `SESSION_LOCKED`. On an unlocked session the check declines the app prompt and expects `APP_ACCESS_DENIED`. A timeout, an unrelated error or another tool call fails the check. The run grants no OS permissions and makes no assertion about interaction after authorization.

### Check signed first-edit routing

Close the previous test engine first. Even a different quantization of the same model holds the machine-wide lease. For 0.5.0, run the following after the gallery completes.

```sh
uv run --locked python scripts/check_signed_edits.py \
  --image dist/distribution/EvonWork-0.5.0-arm64.dmg \
  --target "$NANO_TARGET_DIR" --draft "$NANO_DRAFT_DIR" \
  --output website/public/assets/releases/v0.5.0/edit-routing.json
```

The three fixed file-read histories exercise a tax change, a variable rename and a short lookup. Check exact streamed text, completion counts, draft acceptance and the owner trace. A target-only lookup can omit expert rows. Its token sources must still all be target tokens. This functional test has no speed threshold. Performance comparisons require a separate matched study.

### Reproduce the browser comparison

For the December 14 browser-backend comparison, the control is the packaged Browser preset from commit `5a22445175c42d7a4eb151861ad1f27b1d62b19b` using Playwright MCP 0.0.87 and local Chrome. The candidate is the native arm64 Lightpanda 1.0.8 browser. Run both through the same Work tool interface, loopback form and receipt grader on the reference M2 Max. Use three fresh processes per backend, alternate the order, keep weights unloaded, leave filesystem caches warm and sample process-tree RSS every 50 ms. Time the first approved open and the complete form task. Adopt the candidate if all three receipts pass and its median sampled peak RSS is below the control. Report browser compatibility, exact versions, individual results and the measurement limits. Inference throughput is measured independently.

All six measured tasks returned the expected receipt. The pilot missed the short-lived browser child twice. The final sampler kept each process alive for 500 ms after recording the receipt, so the hold contributed only to memory observation. The lower median process-tree peak qualified Lightpanda for the Browser preset. Pages that depend on a visual canvas or an authenticated browser profile remain separate compatibility cases. [Individual runs, medians and excluded pilot](../website/public/assets/releases/v0.4.0/browser-resources.json)

In the initial six-run pilot, the 50 ms sampler missed the native child in two candidate runs. Retain those observations as a pilot. In the acceptance run, hold both browsers open for 500 ms **after** recording the form time and require a sample containing the driver and a browser process.

### Update previews

Write a short headline and two or three concrete benefits in
`desktop/updates/<version>.txt`. The build embeds the same plain text in
the signed app and update feed. Open Software Update Settings… → What’s New… to read
it offline. A new background discovery requests alert permission and can
display one notification per build. If alerts are unavailable, the active
window displays a clickable banner. Disable notifications separately from
daily checks. Opening a notice never starts an installation.

Run `make ui-lint` and the signed updater lifecycle test. Check that the
preview fits both appearances and that a stale notification cannot open a
different release. Older clients use their original Sparkle interface until
they install a client with notification support.
