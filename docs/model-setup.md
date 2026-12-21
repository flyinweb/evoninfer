# Set up Qwen4 on a Mac

## Development preview

Open **Server → Profiles** and choose **Get started** or **New profile**. Choose a task, review this Mac’s recommendation and confirm the download. To select **MemoryLake-Agent-IQ1**, expand **Change model or weights**. You can prepare another profile while one is running. When the files are verified, review the switch manually. See [the interaction review and troubleshooting guide](profile-design-review.md).

## EvonWork 0.9.0

[Local preflight, self-check reports and workload calibration](adaptive-inference.md) are available in EvonWork 0.9.0.

Open **Server → Model setup**. An offline Playground also offers **Set up local inference**. The wizard inspects the Mac running the local EvonWork host. When Work is connected to a remote endpoint, choose **Set up this Mac**.

On an Apple silicon Mac with **16 GB of total unified memory**, look for **GGUF UD-IQ1_S** under **Weight package**. Choose **Prepare and start**, keep **Automatic**, and review the three memory figures together. A 12 GiB engine limit leaves 4 GiB for macOS, Work and other apps. The 19.81 GiB download is the SSD size of two weight files. The [hardware matrix](performance/mac-hardware-matrix.md) describes Metal with a bounded Splash row cache on compatible Macs, CPU fallback and the 32, 64 and 96 GB profiles. Automatic allows one IQ1_S conversation, target-only generation and up to 16,384 context tokens. The final setup step generates a streamed answer and grades a fresh tool result on your Mac. [Memory sizing and permissions](operator-guide.md#set-up-a-mac-with-16-gb-of-total-memory)

![Model setup comparing twelve pinned weight packages with MLX Q3 selected for download on the reference Mac](assets/model-setup.png)

## Choose your IQ1 weights

Open **Server → Model setup → Prepare and start**. Select **GGUF UD-IQ1_S**.
Choose **Original** for the default or **MemoryLake-Agent-IQ1** (`iq1-research-v1`) for the experimental
expert refit. Review the file list, engine limit and confirmation before starting.
The refit uses one Metal conversation and SSD-backed rows. It cannot use
DFlash2, CPU-only inference or recirculation. No experimental tool policy is enabled.

| What you already have | What setup reads or downloads |
| --- | --- |
| Both pinned stock files on the same APFS volume | A 1,610,067,542-byte patch. Setup verifies the base and reconstructs the expert shard beside the original. |
| Full refit in a local source folder | Two files named `evon-00001-of-00002.gguf` and `evon-00002-of-00002.gguf`. Setup verifies and privately copies them. |
| No matching local model | Both refit shards, 20.16 GiB in total. |

The original uses 19.81 GiB of SSD storage. Plan for the patch and a separate
9.44 GiB expert file when upgrading. APFS can clone the unchanged n-gram table.
On a 16 GB Mac, allow 12 GiB for inference and leave 4 GiB for macOS and other
apps. The 96 GiB reference Mac ran with this limit. Its free system memory,
file cache and SSD are different from those of a physical 16 GB machine.

The signed index pins [Hugging Face](https://huggingface.co/flyinweb/evoninfer-weights/tree/6b9bcef569dab934c21786cc4ac90adbb8a5062a)
and a [GitHub mirror](https://github.com/memorylake-ai/evoninfer-weights/releases/tag/iq1-research-v1).
For offline use, stage the full pair first. Keep the original library intact.
To roll back, stop the engine, choose **Original**, review the plan and start
again. Verify the stream and fresh tool receipt in **Diagnostics → Self-check**.
A failed check leaves the last verified selection in place.

**Check model updates** contacts GitHub for signed metadata. **Enable daily
checks** opts into a check when opening setup, at most once a day after a
successful check. Disable it for offline operation. A catalog update cannot
install a model, change your choice or run code. Reader updates ship through
signed EvonWork releases. Updating the app does not replace your models.

## Automatic startup

[How EvonWork selects a profile and qualifies a worker](mac-startup.md)
covers first launch, engine restart, private cache controls and the optional
Recirculation experiment. Check the version and capabilities of the installed
reader before comparing an installer with the source build.

## Choose

| Action | What happens after confirmation |
| --- | --- |
| Prepare and start | Verify or download the selected files, start one local API with the chosen settings, then test its streaming and tool results. |
| Download files only | Prepare an immutable snapshot for the selected reader. This works for all 12 weight packages, including Q3 text, Q6, Q8, GGUF and the BF16 reference. |
| Test running engine | Reuse the current local API and its active settings. Stream a known answer and complete a fresh, read-only CI tool fixture. |

The native worker can serve the pinned MLX Q4 target. Automatic includes DFlash2 at 64 GiB of installed RAM and a 48 GiB effective budget. It starts with 32,768 tokens. A 96 GiB Mac with a 72 GiB budget defaults to 65,536 tokens. Existing choices stay in place. Use **Use recommendation** to adopt the new defaults, or clear **Include DFlash2 draft weights** to keep target-only Q4. Choose a use case or enter context, concurrent conversations and a total memory budget in MiB. Zero uses 75% of physical memory. Edited budgets update the recommendation. Select **Use recommendation** to apply it. A manual selection stays visible when the runtime cannot serve it. Experimental starts require a separate acknowledgment.

Automatic considers supported Metal and CPU readers for IQ1_S and IQ2_XXS and the standard Metal kernel for MLX Q4. On its matching 96 GiB, 38-core M2 Max, locally built buffered and embedded archives can also be selected. Install them in the source build's qwen4-m2max directory or under the private state directory in kernels/buffered or kernels/embedded. The catalog checks the archive checksum, revisions and OS build. The worker verifies the shader and weight layout and setup checks for real archive hits. [Build a local archive](qwen4-m2max.md)

## Pick a use case

Choose **Prepare and start**, then pick the task that best describes your next session. Switching cards fills in the settings for review. It keeps the weight package, folders and engine budget. It does not start a download or interrupt a running server.

| Use case | Example | What changes |
| --- | --- | --- |
| Everyday work | Summarize the last failed build. | One conversation. Automatic uses up to 16K on disk-backed weights. On eligible Q4 Macs it uses DFlash2 and 32K or 64K. |
| Read a codebase | Find where billing limits are enforced. | One 32K conversation. IQ1 and IQ2 process 2,048 prompt tokens per batch. Q4 skips the draft model. |
| Iterative coding | Change a retry limit and check the same files again. | IQ1 uses 32K with four checkpoints and 512-token batches. Keep the same private session and unchanged opening text to benefit from reuse. |
| Long conversations | Compare decisions across several meetings. | IQ2 uses 32K and 256-token batches to reduce working memory. The first reply takes longer. |
| Shared server | Give four people separate conversations. | Q4 reserves four 16K slots. Configure individual keys separately. This choice does not expose a network port. |

The 32K disk-backed readers are experimental. IQ1 needs a compact-capable Metal reader, a 12 GiB engine budget and 4 GiB left for macOS. IQ2 needs a 24 GiB budget and 8 GiB left. Both require Splash PLE and one conversation. The wizard explains unavailable choices. Review the selected settings and warnings before accepting a trial. To undo manual changes, select the card again.

**Read the timing by task.** The cards quote December 2026 source studies on one 96 GiB M2 Max with software memory limits. They do not predict the speed of a physical 16 GB Mac or certify a signed installer. A first read measures prompt processing. A cached edit can reuse earlier work. Report decode excludes prompt processing. Short agent tasks include tool round trips. For local measurements, use **Local tuning** after starting the engine.

| Evidence | What to compare |
| --- | --- |
| [Short tasks](performance/qwen-prefill.md) and [profile matrix](performance/mac-hardware-matrix.md) | Repeated IQ1 runs, IQ2 CI wall time and Q4 report generation |
| [Large batches](performance/thin-metal.md) and [32K edits](performance/32k-prefill.md) | First reads and matching-prefix reuse |
| [32K agent and code trials](performance/iq2-spacing.md) | Q4 target-only and draft-assisted requests |

## Review storage and memory

Under **Model storage and existing weights**, select an existing install library, including a mounted external SSD, or supply a folder containing the pinned weights. The macOS folder picker and direct host paths are both supported. An explicit installation uses a dedicated evoninfer-models subdirectory on the chosen volume. A complete source snapshot can be used in place when the default library is selected. The default search includes configured target and draft paths and pinned Hugging Face cache snapshots.

Switching between **GGUF UD-IQ1_S** and **GGUF UD-IQ2_XXS** can reuse
the same 10.73 GiB embedding table. Expand the file list to check its local
source and the remaining download. With the other package installed, only
the missing main shard needs a download. The installer verifies the locked
digest and links or copies the table under the target filename. Keep space
for a full copy if the volume cannot create hard links.
[Weight placement and verification](performance/qwen-weight-placement.md)

The review shows remaining model network bytes, installation storage allowance, weight-file bytes, engine budget and the room those weights leave for runtime allocations. Same-volume files can be hard-linked. The storage allowance covers an ordinary copy. Expand each snapshot and file to see its destination, revision, byte size, digest and any reusable source. Size matches still require digest verification. The optional prefix disk cache grows separately. The Mac disk image includes the inference runtime. Only missing model files require a download. To set up an offline Mac, copy the signed DMG and both complete model folders from another machine or an external drive. For the optional DFlash2 draft, keep `Qwen4-35B-A3B-4bit` and `Qwen4-35B-A3B-Dflash2` side by side. In **Reuse weights from**, choose their parent folder. Continue after the review shows zero remaining network bytes. You can leave the draft disabled to run the Q4 target alone.

Local chat, workspace file tools, tracing and bundled tests use the installed runtimes and local files. Web searches, remote connectors and optional tools such as the upstream Office kit need their own service or resources. [Harness optional resources](https://github.com/deepseek-ai/deepseek-harness/blob/master/python/sdk-runtime/README.md)

The 61.08 GiB historical peak applies to a 96 GiB M2 Max Q4/DFlash2 run at 16,384 tokens with up to eight slots. A different context, draft, workload or precision can change that peak. The native MLX worker keeps its mapped n-gram tables. The GGUF Metal reader uses a bounded Splash row cache. Local Q3/Q6/Q8 execution remains qualification work. [Precision evidence and Mac coverage](qwen4-precision.md)

### Verify a 16 GB Mac from a source checkout

The setup wizard includes a streaming and tool check. Maintainers can also test the installed application's Work interface with the same disk-backed model. Stop the local Server first to release its model lease. Set the library path to the folder containing `UD-IQ1_S`. The first command provisions the test browser and requires a connection. Once the weights and test dependencies are installed, the check runs locally.

```sh
uv run --locked playwright install webkit
uv run --locked python scripts/qualify_paged_model.py \
  --engine /Applications/EvonWork.app/Contents/Resources/local-engine \
  --library "/path/to/the/model/library" --with-work \
  --setup-gallery small-mac-screens --output small-mac.json
```

The report includes installed memory, virtualization status, the engine limit, peak resident memory and system swap samples. Work must answer a greeting and read a newly generated value from its workspace in the same conversation. The gallery shows the signed wizard's automatic recommendation and its **Engine ready** result after verifying both local shards. On a larger Mac, omit `--setup-gallery` to exercise the same model and 12 GiB engine limit. The report identifies the actual hardware.

For 0.5.0, an earlier signed candidate (build 11) ran in a macOS 15.7.7 guest with 16 GiB total, six virtual CPUs and a local APFS model volume. The guest had host-only networking. After both Work turns, Chromium reported the network offline. The greeting took 138 seconds and the following file task took 271 seconds. The API and model worker together peaked at 10.18 GiB of resident memory. All 31 system samples recorded normal memory pressure and zero swap usage. A physical 16 GB Mac still needs a separate trial. To repeat the Chromium case, install the Playwright Chromium browser in the guest and pass `--chromium /path/to/Chromium` to the same command. [Whole-system record](../website/public/assets/releases/v0.5.0/macos-16gb.json) · [Setup recommendation](../website/public/assets/releases/v0.5.0/setup-16gb.png) · [Engine ready](../website/public/assets/releases/v0.5.0/setup-16gb-ready.png)

## Run and resume

Choose **Download connections** in **Model setup**. The default is four. The limit of one to eight applies across the whole download, including simultaneous files and 64 MiB ranges of a large weight shard. A source that only supports a full response uses one stream per file. The review shows the saved bytes and remaining transfer. [Narrow-screen setup](assets/model-setup-mobile.png)

Choose **Pause setup** to stop. Return to **Resume download…** on the same Mac and select the same model library. You can change the connection limit under **Back to choices**. A second window can observe or pause the active job. Each file becomes available after its full pinned digest passes. Large shards write directly into one staging file on the destination volume. After an abrupt exit, each active range resumes from its last checkpoint, recorded every 8 MiB. Earlier EvonWork contiguous partial files can also be resumed. If the source stops supporting ranges on a partially downloaded file, review the revised full transfer size before proceeding.

For the Q4 target and DFlash2 draft, the CLI uses the same download and verification path. Press Ctrl-C to pause, then run the command again. The wizard and CLI can share EvonWork partial transfers in the same destination folder. Both can reuse complete pinned Hugging Face snapshots. The CLI honors `NANO_TARGET_DIR` and `NANO_DRAFT_DIR`.

```sh
evoninfer models fetch --workers 8
```

On the reference M2 Max, resuming the same 64 MiB of a pinned DFlash2 weight from Hugging Face took 37.71 and 47.79 seconds with one connection, and 24.65 and 27.40 seconds with four. Pooling the two runs per setting gives 39.1% less transfer time with four. All four completed files passed their full SHA-256 check. These timings cover the missing bytes on one network route. [Download trial and case records](performance/experiments/dflash2-http-resume/review.json)

**Engine ready** requires a complete event stream containing the expected answer and a correct two-turn agent exchange using a fresh receipt. The result records the first visible token delay and the engine's reported peak. **Open Playground** returns to the current conversation. **Files ready** confirms snapshot integrity for download-only work.

Closing the EvonWork that started an engine releases that engine. EvonWork can attach to an independently managed API for background service. Each locally launched engine still uses the machine-wide model ownership lock. Engine startup diagnostics are written to the private state directory in setup-engine.log.

The distributed client on the reference Mac verified 19 local files with zero model bytes downloaded. With the worker initially unloaded, the first visible answer arrived in 6.976 seconds. The two tool turns passed and the test released the worker. [Recorded setup measurements](evidence/model-setup.json)

## Diagnose a server that stays offline

In 0.6.0 and 0.7.0, a quick start can send you back to setup without explaining which prerequisite failed. Open **Server → Model setup**, select **Prepare and start**, and review the requirements. On a 32 GB Mac with a compatible Metal GPU and the bundled sparse reader, start with **GGUF UD-IQ2_XXS**, **Automatic**, one conversation, 16,384 tokens and no draft. The default budget is 24 GiB. Leave the remaining 8 GiB for macOS and other apps. A 32K preset has separate constraints. Use **Test running engine** if the local server is already running.

The following diagnostics are available in the development build. The Server view keeps the last failure visible across page changes. The menu bar shows a clickable code. **Review setup** opens the configuration. A background launch stays pending until the local API answers. A failed readiness check can clear after launchd successfully recovers. **Engine ready** in the wizard also requires the streaming and agent checks.

| Code | What to check |
| --- | --- |
| EVON-SRV-001 | No verified serving profile. Complete Prepare and start once. |
| EVON-SRV-002 | Missing files. Resume and verify the selected snapshot. |
| EVON-SRV-003 | Review changed settings, preset requirements or trial consent. |
| EVON-SRV-004 | Check the installed reader and the weight format. |
| EVON-SRV-005 | Check the engine limit, Metal limit and system reserve. |
| EVON-SRV-006 | Metal detection was inconclusive. Reopen EvonWork and check Hardware. |
| EVON-SRV-007 | The API port is busy. Check ownership before stopping anything. |
| EVON-SRV-008 | Wait for critical memory pressure to clear. |
| EVON-SRV-009 | Check free disk space and write access. |
| EVON-SRV-010 | The worker exited early. Check the exit status and local log. |
| EVON-SRV-011 | No response within ten minutes. Check the last launch stage. |
| EVON-SRV-012 | Check the background job, Login Items & Extensions and its local log. |
| EVON-SRV-013 | Setup was interrupted. Resume verified files. |
| EVON-SRV-014 | Review the streaming answer check. |
| EVON-SRV-015 | Review the agent tool check. |
| EVON-SRV-016 | Check file preparation, network access and integrity verification. |
| EVON-SRV-017 | Refresh Settings and check active requests before restarting. |
| EVON-SRV-018 | Unexpected startup failure. Include the incident ID in a bug report. |
| EVON-SRV-019 | Check the local startup report and engine identity. |
| EVON-SRV-020 | Another setup is active or the reviewed configuration has changed. |
| EVON-SRV-021 | Check the local endpoint and owner key privately. |

**Copy diagnostic** works offline. **Report issue…** shows exactly what you can copy. Opening the GitHub form needs a network connection. No diagnostic data is included in the URL. Paste the reviewed text into the optional startup field and add reproduction steps. GitHub issues are public. Never paste credentials, launch links, unedited logs, personal paths or conversation contents.

For local inspection, the default state folder is `~/.evoninfer`. Older installations may use `~/.nanoagent`. The foreground worker writes `setup-engine.log` and the login service appends to `background-server.log`. A preflight failure may create neither file. Compare modification times with the attempt before drawing conclusions from an older log. A process exit code alone cannot establish an out-of-memory failure.
