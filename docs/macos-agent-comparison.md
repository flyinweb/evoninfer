# Agent comparisons on Apple silicon

The reference host is a MacBook Pro with an M2 Max, 38 GPU cores, 96 GiB of unified memory and macOS 26.6.2. The [Agent lab](https://evonwork.vercel.app/#agent-lab) links each result to case-level records. Workloads involving different weights, templates or reasoning settings have their own labels.

## Mac runtimes

| Project | Mac inference path and agent interface |
| --- | --- |
| EvonInfer | The packaged Metal engine combines Qwen4, DFlash2, resident conversation slots, scoped prefix reuse and the inferd scheduler. The reference [qualification](qualification.md) records exact receipts and lost passes. |
| Stock nanoattention | The [recorded control](evidence/qualified-agents.json) uses v0.3.75 on the same hardware with the same target, draft, requests, reasoning settings and output cap. |
| oMLX | Apple silicon model server with continuous batching and SSD-backed prefix caching. Release v0.8.6rc1 adds native Qwen4-35B-A3B support with the RadixArk DFlash2 drafter. [Project](https://github.com/jundot/omlx) · [Release](https://github.com/jundot/omlx/releases/tag/v0.8.6rc1) |
| Ollama | Its Mac runtime exposes local tool calls and accepts GGUF imports. Choose a model and template that support the required tool protocol. [Mac installation](https://docs.ollama.com/macos) · [Tool calling](https://docs.ollama.com/capabilities/tool-calling) |
| LM Studio | The Mac app supports Apple silicon and can serve local models through its OpenAI-compatible API. Record the selected runtime and model file for any comparison. [System requirements](https://lmstudio.ai/docs/app/system-requirements) · [Tool use](https://lmstudio.ai/docs/developer/openai-compat/tools) |
| Jan | Jan Desktop supports local llama.cpp inference, a local API server and MCP connectors. A result from llama-server alone would not measure the full Jan application. [Local engine](https://docs.jan.ai/desktop/local-engine/llama-cpp) · [Local API](https://docs.jan.ai/desktop/api-server) |
| GPT4All | Its desktop LocalDocs workflow retrieves passages from local files. Tool invocation and an exact returned receipt are separate requirements of the CI workload. [Desktop quick start](https://docs.gpt4all.io/gpt4all_desktop/quickstart.html) · [LocalDocs](https://docs.gpt4all.io/gpt4all_desktop/localdocs.html) |
| llama.cpp | The Metal backend serves GGUF on Mac. The server supports DFlash2 via a draft GGUF and a speculation setting. Matching the quantization family alone does not establish identical numeric weights. [Server options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) |
| MLX LM | Apple's MLX LM provides generation and prompt caching. The pinned-checkpoint resolver check is below. [Project](https://github.com/ml-explore/mlx-lm) |

## MLX LM

On this Mac, the released MLX LM 0.32.2 resolver and upstream commit `3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca` both returned `ValueError: Model type qwen4_moe not supported.` for the unmodified pinned target configuration. The config declares `Qwen4MoeForConditionalGeneration`. This check exercised model class selection before loading weights or timing a generation. It covers this checkpoint and these two resolvers. Alternative Qwen4 exports and downstream forks can use different model mappings. [Pinned target](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209) · [Upstream class selection](https://github.com/ml-explore/mlx-lm/blob/3c5fda5c25b7a0822fbd5db7d4b9223a6f9a18ca/mlx_lm/utils.py)

## Reproduction

Follow the [external endpoint protocol](evaluation.md#compare-another-local-server). Grade the same seeded ticket, tool arguments, status and receipt. Retain every failure and aggregate total passing tickets over the full wall clock.
