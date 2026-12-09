# EvonInfer engine for Apple silicon

This package runs Qwen4-35B-A3B with a DFlash2 draft on a local Mac. It includes the compiled arm64 engine, scheduler, web console and built-in evaluation datasets. The current native worker declares macOS 26.6.2 as its minimum. The qualified host is a 38-core GPU M2 Max with 96 GiB of unified memory running macOS 26.6.2. The macOS desktop client is a separate disk image and can use an engine on another machine.

## First launch

1. Extract the archive into a writable folder. Open Terminal in the extracted folder.
2. Install [uv](https://docs.astral.sh/uv/getting-started/installation/). First launch uses an internet connection or a populated uv cache to install the locked Python dependencies.
3. Run these commands to verify the four built-in datasets, download the pinned target and draft, and start the server. The weight files occupy 30.68 GiB in total. Allow more space for dependencies and the disk cache.

```sh
./evoninfer selftest
./evoninfer models fetch
./evoninfer serve
```

You can also place a symbolic link to the `evoninfer` launcher on your command path. Keep the extracted package directory in place.

The terminal displays a ready message with the API base URL. The default is `http://127.0.0.1:18767/v1`. Keep that terminal open while using the engine. Press Control-C to stop it.

## Generate and inspect a response

Open **EvonInfer** from the desktop disk image, or open a second terminal in the engine folder and run `./evoninfer console` for the browser client. Both clients open in **Playground** and discover the last local endpoint for the same macOS user. Choose **Agent tool → Send request → Return fixture result**, then select **Trace** for the current call. Use **API debug** to edit a raw request. For graded tests, under **Datasets**, select **Agent work orders**, choose one case and run it. Click its result to inspect the tool and receipt check. Enable **Request traces** before a run to see its timings.

For another client, generate a named application key under **Settings → Access** and enter it in that client's credential field. The server accepts the documented OpenAI Chat Completions and stateless Responses operations. The model ID is `qwen4-35b-a3b`.

## Guided setup

The desktop client includes a local engine. In either EvonWork client, choose **Model setup** to compare weights, set an install volume, inspect the pinned files, and test streaming and tools. **Test running engine** connects to an existing local service. [Model setup guide](model-setup.md)

## Existing weights and diagnostics

Set `NANO_TARGET_DIR` and `NANO_DRAFT_DIR` to existing directories for the pinned target and draft before starting the engine. Run `./evoninfer doctor` to check paths, the local endpoint and the native installation. For a busy port, start with `./evoninfer serve --port 18867`. Use the URL printed by that process.

For agents that reuse a short system prompt or tool catalog, `./evoninfer serve --prefix-first-tokens 1024` can restore an exact 1,024-token opening prefix within the same caller scope. Subsequent checkpoints follow the 2,048-token grid. The default first checkpoint is 2,048 tokens. Enable per-call recording in EvonWork to see how many tokens each request restored.

The archive's `SHA256SUMS` covers its distributed payload. From the extracted folder, run `shasum -a 256 -c SHA256SUMS`. Original code uses Apache-2.0. The package includes upstream license texts and notices.
