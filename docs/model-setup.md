# Set up Qwen4 on a Mac

Open **Model setup** in the sidebar. An offline Playground also offers **Set up local inference**. The same wizard serves the macOS app and the web console. It inspects the machine running the local EvonWork host. A EvonWork connected to a remote endpoint offers an explicit **Set up this Mac** action.

![Model setup comparing twelve pinned weight packages with MLX Q3 selected for download on the reference Mac](assets/model-setup.png)

## Choose

| Action | What happens after confirmation |
| --- | --- |
| Prepare and start | Verify or download the selected files, start one local API with the chosen settings, then test its streaming and tool results. |
| Download files only | Prepare an immutable snapshot for the selected reader. This works for all 12 weight packages, including Q3 text, Q6, Q8, GGUF and the BF16 reference. |
| Test running engine | Reuse the current local API and its active settings. Stream a known answer and complete a fresh, read-only CI tool fixture. |

The native worker can serve the pinned MLX Q4 target. DFlash2 is optional. Choose a workload preset or enter context, concurrent conversations and a total memory budget in MiB. Zero uses 75% of physical memory. Edited budgets update the recommendation. Select **Use recommendation** to apply it. A manual selection stays visible when the runtime cannot serve it. Experimental starts require a separate acknowledgment.

Standard Q4 Metal is the automatic kernel. On its matching 96 GiB, 38-core M2 Max, locally built buffered and embedded archives can also be selected. Install them in the source build's qwen4-m2max directory or under the private state directory in kernels/buffered or kernels/embedded. The catalog checks the archive checksum, revisions and OS build. The worker verifies the shader and weight layout and setup checks for real archive hits. [Build a local archive](qwen4-m2max.md)

## Review storage and memory

Under **Model storage and existing weights**, select an existing install library, including a mounted external SSD, or supply a folder containing the pinned weights. The macOS folder picker and direct host paths are both supported. An explicit installation uses a dedicated evoninfer-models subdirectory on the chosen volume. A complete source snapshot can be used in place when the default library is selected. The default search includes configured target and draft paths and pinned Hugging Face cache snapshots.

The review shows remaining model network bytes, installation storage allowance, weight-file bytes, engine budget and the room those weights leave for runtime allocations. Same-volume files can be hard-linked. The storage allowance covers an ordinary copy. Expand each snapshot and file to see its destination, revision, byte size, digest and any reusable source. Size matches still require digest verification. The optional prefix disk cache grows separately. The Mac disk image includes the inference runtime. Only missing model files require a download. To set up an offline Mac, copy the signed DMG and both complete model folders from another machine or an external drive. For the optional DFlash2 draft, keep `Qwen4-35B-A3B-4bit` and `Qwen4-35B-A3B-Dflash2` side by side. In **Reuse weights from**, choose their parent folder. Continue after the review shows zero remaining network bytes. You can leave the draft disabled to run the Q4 target alone.

Local chat, workspace file tools, tracing and bundled tests use the installed runtimes and local files. Web searches, remote connectors and optional tools such as the upstream Office kit need their own service or resources. [Harness optional resources](https://github.com/deepseek-ai/deepseek-harness/blob/master/python/sdk-runtime/README.md)

The 61.08 GiB historical peak applies to a 96 GiB M2 Max Q4/DFlash2 run at 16,384 tokens with up to eight slots. A different context, draft, workload or precision can change that peak. The native n-gram tables retain their resident mapping. SSD row caching and local Q3/Q6/Q8 execution remain qualification work. [Precision evidence and Mac coverage](qwen4-precision.md)

## Run and resume

Choose the final action on the review screen. A second window can observe or pause the same job. The downloader writes temporary files, resumes validated byte ranges, verifies pinned Hub digests and publishes complete files atomically. If the source ignores a range request, review the full download size before retrying. A damaged existing snapshot can be repaired into a separate managed folder. Verified files survive a pause, window exit and process interruption.

**Engine ready** requires a complete event stream containing the expected answer and a correct two-turn agent exchange using a fresh receipt. The result records the first visible token delay and the engine's reported peak. **Open Playground** returns to the current conversation. **Files ready** confirms snapshot integrity for download-only work.

Closing the EvonWork that started an engine releases that engine. EvonWork can attach to an independently managed API for background service. Each locally launched engine still uses the machine-wide model ownership lock. Engine startup diagnostics are written to the private state directory in setup-engine.log.

The distributed client on the reference Mac verified 19 local files with zero model bytes downloaded. With the worker initially unloaded, the first visible answer arrived in 6.976 seconds. The two tool turns passed and the test released the worker. [Recorded setup measurements](evidence/model-setup.json)
