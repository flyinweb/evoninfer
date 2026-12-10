# Agent comparisons on Apple silicon

The benchmark tables below preserve their original run dates, workload and software revisions. The website shows the M2 Max single-client record and the matched four-client runtime comparison. The chart links to the current signed installer’s dated case records. [Mac benchmark results](https://evonwork.vercel.app/#mac-runtimes)

The reference host is a MacBook Pro with an M2 Max, 38 GPU cores, 96 GiB of unified memory and macOS 26.6.2. The [Agent lab](https://evonwork.vercel.app/#agent-lab) links each result to case-level records. Workloads involving different weights, templates or reasoning settings have their own labels.

## Four callers on one Mac

In the original December 10 runtime comparison, the installed EvonInfer completed all 32 tickets at 12.00 correct jobs per minute. The fastest measured peer, nanoattention 0.3.77 with its cartridge cache enabled, completed 26/32 at 23.23. oMLX completed 28/32 at 11.67. The upstream nanoattention default with caching disabled delivered 3.24. These four profiles used the same target and draft files.

| Runtime | Passed | Correct jobs/min | P95 ticket | Total wall time |
| --- | ---: | ---: | ---: | ---: |
| EvonInfer 0.1.0 | 32/32 | 12.00 | 22.07 s | 160.06 s |
| nanoattention 0.3.77 · cache on | 26/32 | 23.23 | 11.86 s | 67.15 s |
| oMLX 0.8.6rc1 | 28/32 | 11.67 | 42.75 s | 143.97 s |
| nanoattention 0.3.77 | 25/32 | 3.24 | 59.16 s | 463.66 s |
| nanoattention 0.3.75 | 25/32 | 3.25 | 59.45 s | 462.11 s |
| llama.cpp b13104 (GGUF) | 3/32 | 1.27 | 35.48 s | 141.44 s |
| Ollama 0.40.21 | 0/32 | 0.00 | 29.79 s | 124.52 s |

### Paired correctness

| Peer vs. EvonInfer | Both pass | Only EvonInfer passes | Only peer passes | Both fail |
| --- | ---: | ---: | ---: | ---: |
| nanoattention 0.3.77 · cache on | 26 | 6 | 0 | 0 |
| oMLX 0.8.6rc1 | 28 | 4 | 0 | 0 |
| nanoattention 0.3.77 | 25 | 7 | 0 | 0 |
| nanoattention 0.3.75 | 25 | 7 | 0 | 0 |
| llama.cpp b13104 | 3 | 29 | 0 | 0 |
| Ollama 0.40.21 | 0 | 32 | 0 | 0 |

- **nanoattention 0.3.77 · cache on** — 5 × final message was not a JSON document, 1 × unexpected tool call after the observation.
- **oMLX 0.8.6rc1** — 3 × final message was not a JSON document, 1 × unexpected tool call after the observation.
- **nanoattention 0.3.77** — 7 × final message was not a JSON document.
- **nanoattention 0.3.75** — 7 × final message was not a JSON document.
- **llama.cpp b13104** — 28 × tool selection or ticket mismatch, 1 × final message was not a JSON document.
- **Ollama 0.40.21** — 32 × tool selection or ticket mismatch.

### Measurement

The endpoint receives eight fresh CI tickets per seed from up to four clients. Each ticket has a 160-line reference directory and a new receipt available only from its tool. The first turn must return one structured `read_ci_run` call with the right ticket. The second must return a JSON object equal to the tool observation. The grader keeps every requested ticket. A quick incorrect answer consumes time and earns zero credit. P95 includes incorrect tickets, which can end after a single model call.

Each engine ran alone with a fresh process and application cache per seed. One untimed “Reply only with 42.” request warmed the engine. The clock covered all eight tickets together. We kept the operating system file cache, left thermal control to macOS and used a normally running MacBook Pro. Weight downloads and checksum verification finished before timing. Order rotated across the five primary profiles. The Ollama GGUF and cache-enabled nanoattention trials followed that rotation. The ledger gives the actual order, UTC timestamps, binary revisions, weight hashes and case durations. [Machine-readable record](evidence/macos-agent-peers.json)

The headline uses the installed default engine. The optional M2 Max Metal specialization, prefix prefill microbenchmark, older package qualification and single-client recurrent workloads each have separate controls. This run measures one fixed tool workflow on one Mac. It does not measure autonomous coding success, long-horizon completion or pure decode tokens per second. [Additional workloads](qualification.md)

### Checkpoints and request settings

| Profile | Input and runtime configuration |
| --- | --- |
| EvonInfer 0.1.0 | Packaged Metal engine, default worker selection, 16,384 context. The qualification client requested native timing data. |
| nanoattention 0.3.77 and 0.3.75 | Unmodified upstream native executables and their respective Qwen4 Python adapters. Both adapters have the same file digest. The runs share the exact MLX target and draft files with EvonInfer. [v0.3.77](https://github.com/justrach/nanoattention/releases/tag/v0.3.77) · [v0.3.75](https://github.com/justrach/nanoattention/releases/tag/v0.3.75) |
| oMLX 0.8.6rc1 | Signed macOS distribution using the same MLX files, a new server directory per seed, its native scheduler and paged cache. The runtime reported DFlash2 block size 4 and target layers 19, 23, 27, 31 and 35. [Release](https://github.com/jundot/omlx/releases/tag/v0.8.6rc1) |
| llama.cpp b13104 | Metal, four slots, 16,384 tokens per conversation, GGUF UD-Q4_K_M plus the BF16 DFlash2 GGUF and embedded Jinja template. The runtime confirmed the draft used target features on device. Its quantizer, chat template and request profile differ from the MLX runs. [Release](https://github.com/ggml-org/llama.cpp/releases/tag/b13104) · [Target](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_M) · [Draft](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/tree/66d7eb473e4a26ce6331e7cf78a2551b439e341a) |

The common MLX files came from the pinned [target](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209) and [draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7). All timed profiles used temperature zero, a 256-token limit per turn and disabled reasoning in the tested configuration. The qualification request includes `reasoning_effort="off"`, `max_completion_tokens` and a seed-specific `user`. llama.cpp used `max_tokens`, omitted the user field and disabled reasoning at the server.

This is an end-to-end API comparison. EvonInfer can remove a single Markdown fence around otherwise valid JSON and can make a bounded formatting retry. That work and its time count in the installed score. The grader checks the actual values independently. Native request counters are present in the case records when returned by the endpoint. [Delivery implementation and controls](technical-report.md)

A separate pilot on the installed EvonInfer endpoint passed 1/8 with a portable request that omitted both explicit reasoning and the user scope. Seven tickets missed the expected tool selection. Its service state also differed. This pilot does not isolate a single cause. Client integrators should reproduce the request profile they plan to ship.

### Reproduce a profile

Use the [benchmark CLI and pooling command](evaluation.md#compare-another-local-server). Set `TARGET` and `DRAFT` to the local directories at the two revisions above. Let `RUN_DIR` point to a fresh writable directory for each seed. Configure your own local endpoint key. Use the same eight tickets and four clients for each of 1208, 1209, 1217 and 1301. Restart the server and warm it once before each seed. Paths below are placeholders for files on the operator’s Mac.

```sh
# Installed EvonInfer, archived arm64 package.
EVONINFER_HOME="$RUN_DIR" NANO_TARGET_DIR="$TARGET" NANO_DRAFT_DIR="$DRAFT" \
  /path/to/evoninfer serve --port 44265 --context 16384

# Stock nanoattention, from the matching release checkout.
python /path/to/stock/tools/qwen4_adapter.py "$TARGET" \
  --binary /path/to/stock/nano --draft "$DRAFT" --context 16384 --port 44263

# For the cache-enabled nanoattention control, add --cache-dir "$RUN_DIR/cartridges"
# to the stock command. Each seed starts with an empty directory and the upstream 12 GiB default.

# oMLX, with the signed app and a model directory containing a
# qwen4-35b-a3b symlink to TARGET. Write model_settings.json in RUN_DIR first.
"/path/to/oMLX.app/Contents/MacOS/omlx-cli" serve \
  --base-path "$RUN_DIR" --model-dir "$MODEL_DIR" --host 127.0.0.1 --port 44261

# llama.cpp, with the first of the two verified target shards.
llama-server -m "$GGUF_FIRST_SHARD" -md "$GGUF_DRAFT" --spec-type draft-dflash2 \
  -a qwen4-35b-a3b -c 65536 -np 4 --kv-unified-per-slot 16384 \
  --reasoning off --jinja --chat-template-kwargs '{"enable_thinking":false}' \
  --no-webui --host 127.0.0.1 --port 44264 --api-key-file "$KEY_FILE"
```

The oMLX per-seed settings file uses the real absolute draft path.

```json
{
  "version": 3,
  "models": {
    "qwen4-35b-a3b": {
      "is_default": true,
      "max_context_window": 16384,
      "enable_thinking": false,
      "chat_template_kwargs": {"enable_thinking": false},
      "dflash_enabled": true,
      "dflash_draft_model": "/path/to/DFlash2",
      "dflash_draft_quant_enabled": false
    }
  }
}
```

## Mac runtimes

| Project | Mac inference path and agent interface |
| --- | --- |
| EvonInfer | The packaged Metal engine combines Qwen4, DFlash2, resident conversation slots, scoped prefix reuse and the inferd scheduler. The reference [qualification](qualification.md) records exact receipts and lost passes. |
| Stock nanoattention | The current comparison runs v0.3.77 and v0.3.75 as separate upstream controls. The [earlier release qualification](evidence/qualified-agents.json) also records a v0.3.75 control. |
| oMLX | Apple silicon model server with continuous batching and SSD-backed prefix caching. Release v0.8.6rc1 adds native Qwen4-35B-A3B support with the RadixArk DFlash2 drafter. [Project](https://github.com/jundot/omlx) · [Release](https://github.com/jundot/omlx/releases/tag/v0.8.6rc1) |
| Ollama | Its Mac runtime exposes local tool calls and accepts GGUF imports. Choose a model and template that support the required tool protocol. [Mac installation](https://docs.ollama.com/macos) · [Tool calling](https://docs.ollama.com/capabilities/tool-calling) |
| LM Studio | The Mac app offers Qwen4 in its Bionic v1.2.5 update and serves local models through its OpenAI-compatible API. [Qwen4 update](https://lmstudio.ai/changelog/bionic-v1.2.5) Record the selected runtime and model file for any comparison. [System requirements](https://lmstudio.ai/docs/app/system-requirements) · [Tool use](https://lmstudio.ai/docs/developer/openai-compat/tools) |
| Jan | Jan Desktop supports local llama.cpp inference, a local API server and MCP connectors. A result from llama-server alone would not measure the full Jan application. [Local engine](https://docs.jan.ai/desktop/local-engine/llama-cpp) · [Local API](https://docs.jan.ai/desktop/api-server) |
| GPT4All | Its desktop LocalDocs workflow retrieves passages from local files. Tool invocation and an exact returned receipt are separate requirements of the CI workload. [Desktop quick start](https://docs.gpt4all.io/gpt4all_desktop/quickstart.html) · [LocalDocs](https://docs.gpt4all.io/gpt4all_desktop/localdocs.html) |
| llama.cpp | The Metal backend serves GGUF on Mac. The server supports DFlash2 via a draft GGUF and a speculation setting. Matching the quantization family alone does not establish identical numeric weights. [Server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) |
| MLX LM | Apple's MLX LM provides generation and prompt caching. The pinned-checkpoint resolver check is below. [Project](https://github.com/ml-explore/mlx-lm) |

## Ollama

The timed 0.40.21 GGUF profile used the same verified UD-Q4_K_M shards and BF16 DFlash2 file as llama.cpp. Its warm-up generated 42. All 32 tickets then failed the first tool selection or argument check. The GGUF import used a Modelfile with `FROM /path/to/target-shard-directory` and `DRAFT /path/to/bf16-draft.gguf`. Start a fresh server for each seed using the imported files, four parallel slots and a 16,384-token context. The other Ollama profile below uses MLX. [Ollama Modelfile](https://docs.ollama.com/modelfile)

The official macOS 0.40.21 distribution imported the pinned MLX target and DFlash2 draft into a fresh store with 1,369 layers. Its first untimed generation returned HTTP 500. The MLX loader expected the host-backed n-gram tensor `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight`. The pinned index names the corresponding table `model.layers.1.ple.ple_embedding.ngram_embedding.0.weight`. The model never reached the timed tickets in this configuration. This is a checkpoint-layout preflight result. [Ollama release](https://github.com/ollama/ollama/releases/tag/v0.40.21) · [Host-backed table loader](https://github.com/ollama/ollama/blob/v0.40.21/mlxrunner/model/qwen4_exp/ple_host.go)

## MLX LM

On this Mac, the released MLX LM 0.32.2 resolver and upstream commit `3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca` both returned `ValueError: Model type qwen4_moe not supported.` for the unmodified pinned target configuration. The config declares `Qwen4MoeForConditionalGeneration`. This check exercised model class selection before loading weights or timing a generation. It covers this checkpoint and these two resolvers. Alternative Qwen4 exports and downstream forks can use different model mappings. [Pinned target](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209) · [Upstream class selection](https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/utils.py)

## Reproduction

Follow the [external endpoint protocol](evaluation.md#compare-another-local-server). Grade the same seeded ticket, tool arguments, status and receipt. Retain every failure and aggregate total passing tickets over the full wall clock.
