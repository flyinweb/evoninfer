# Third-party notices

Original integration, server, EvonWork, evaluators and documentation use Apache-2.0. The following distributed components retain their upstream terms.

| Component | Source revision | Use and notices |
| --- | --- | --- |
| DeepSeek Harness | [dsh-v0.2.2-rc.2](https://github.com/deepseek-ai/deepseek-harness/tree/dsh-v0.2.2-rc.2) | The optional web dependency and macOS client use the official standalone runtime, browser bundle and platform helpers. [MIT](LICENSES/DeepSeek-Harness-MIT.txt) · [Upstream third-party notices](LICENSES/DeepSeek-Harness-third-party.txt) |
| llama.cpp and ggml | [b13104](https://github.com/ggml-org/llama.cpp/releases/tag/b13104) | MIT. The Mac client includes the arm64 server, its dynamic libraries and the upstream license in `local-engine/libexec/llama/LICENSE`. EvonInfer communicates with it over a private Unix socket. |
| Lightpanda Browser | [1.0.8](https://github.com/lightpanda-io/browser/releases/tag/1.0.8) · [corresponding source](https://github.com/lightpanda-io/browser/tree/dc2af9568ce3860c927df39872cf098c0b3f7cc9) | Separate headless arm64 executable under AGPL-3.0. The Work adapter communicates over its standard-input MCP protocol. The exact upstream source archive, build instructions and license accompany the executable in the plugin’s `upstream` directory. |
| macOS Computer Use | [DeepSeek Harness native provider](https://github.com/deepseek-ai/deepseek-harness/tree/dsh-v0.2.2-rc.2/packages/experimental/cua-macos/native) | EvonWork builds the pinned Swift sources with its own permission prompts, app identity, artwork and signature. The provider includes MIT-licensed Cua Driver code and the upstream icon notice. |
| nanoattention native engine | [v0.3.75 at 3177694](https://github.com/justrach/nanoattention/tree/3177694056381261e505c0d22058c545f5eae271) | Zig, Metal and Lean sources with local changes for conversation slots, recurrent rollback, long-prefix storage and build integration. [MIT license](LICENSES/nanoattention-MIT.txt) and [upstream component notices](native/nanoattention/THIRD_PARTY_NOTICES.md). |
| nanoattention Python adapter | [v0.3.71 at 17d0673](https://github.com/justrach/nanoattention/tree/17d0673804853bbf81a94a569d37a71775eb269d) | Adapter and tool-protocol source retained as an API compatibility base, with package-relative imports and local integration. [MIT license](LICENSES/nanoattention-MIT.txt). |
| inferd | [Queue source at c47d1a8](https://github.com/3rg0n/inferd/blob/c47d1a8eb7673d085b631cba142c87d68be8af3c/crates/inferd-daemon/src/queue.rs) | The fusion crate embeds admission queue source and exports a local C ABI. [MIT license](LICENSES/inferd-MIT.txt). |
| MFlashKV | [Batch interface at d9abc9d](https://github.com/MiniMax-AI/MFlashKV/tree/d9abc9d4d152347b2ddcc4bfca6352596f69c326) | The APFS transport compiles the batch interface and implements local storage operations. [MIT license](LICENSES/MFlashKV-MIT.txt). |
| GSM8K | [OpenAI grade-school-math at 3101c7d](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) | Eight indexed test prompts and numeric references. [MIT license](LICENSES/GSM8K-MIT.txt). |
| Aider Polyglot and Exercism | [Python exercises at 7e0611e](https://github.com/Aider-AI/polyglot-benchmark/tree/7e0611e77b54e2dea774cdc0aa00cf9f7ed6144f) | Exercise descriptions, starter modules and test cases for Transpose, Wordy and Bowling. [Exercism license](LICENSES/Exercism-MIT.txt). |
| Geist | [Fontsource variable Geist 5.3.1](https://www.npmjs.com/package/@fontsource-variable/geist/v/5.3.1) | EvonWork self-hosts the Latin variable font. [SIL Open Font License](LICENSES/Geist-OFL.txt). |

The macOS bundle includes the project notices, CPython and PyInstaller notices and a component index generated from its locked Cargo dependency graph under `Contents/Resources/licenses`. A build dependency can appear in this conservative inventory. See [desktop packaging](scripts/build_desktop.py).

The optional multi-turn holdout reads Berkeley Function Calling Leaderboard data and its simulator from a separately supplied [Gorilla revision](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard). The release contains the runner and recorded grades. The benchmark checkout remains a separate dependency.

The Mac app includes CPython 3.12.13 from the arm64 python-build-standalone release dated April 14, 2026. Its build metadata and dependency notices are in `Contents/Resources/local-engine/licenses/cpython-build`. The build verifies the upstream archive and the inference wheel hashes in `uv.lock`. Each wheel retains its distribution metadata and license files in the bundled Python site-packages directory. [Upstream distribution](https://github.com/astral-sh/python-build-standalone/releases/tag/20260414)

Weights are fetched separately. Model cards provide the applicable terms for the [target](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209) and [draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7). The Pi executable and OpenAI client library are separate integrations.

EvonBot includes Node.js 24.22.2 and the production plugin tree from the locked arm64 Harness wheel. The build materializes the wheel’s existing SEA assets so each native addon can be signed with the application’s Developer ID. The upstream Node.js license is at `Contents/Resources/harness/LICENSE`; component notices remain with their packages. [Node.js distribution](https://nodejs.org/dist/v24.22.2/) · [Harness runtime](https://pypi.org/project/deepseek-harness-runtime-bin/0.2.2rc2/)

### Sparkle

The signed macOS app includes Sparkle 2.10.1 from the Sparkle Project for software updates. Its bundled license is at `Contents/Resources/licenses/Sparkle.txt`. [Upstream source and license](https://github.com/sparkle-project/Sparkle/tree/2.10.1)
