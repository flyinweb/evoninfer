# Nanoattention Studio

Run a local agent model on Apple silicon, test its tool calls and inspect each request. The same English workspace runs in a macOS app and in a browser. The inference server runs independently and exposes OpenAI-compatible endpoints.

![Studio connected to an Apple M2 Max inference server](docs/assets/studio-overview.png)

## Open Studio

**Desktop.** Open the arm64 disk image, drag **Nanoattention Studio** to Applications and open it. The library is included. If you already run a compatible server, open **Connection**, enter its `/v1` base URL and key, then select **Test & connect**. A local developer build uses an ad-hoc signature. Public distribution signing is tracked in the [release board](project/STATUS.md).

**Web.** From the source checkout, use Python 3.11 or newer and `uv`. This starts Studio and opens an authenticated browser tab. Weights and build tools are optional for browsing datasets and connecting to an existing engine.

```sh
uv run --locked nanoagent console
```

**First evaluation.** In **Datasets → Agent work orders → Run evaluation**, leave the case limit at one. Open the result to inspect the tool and receipt verdict. In **Request traces**, enable recording before a run to inspect its individual API calls.

## Serve a model on this Mac

**Prebuilt arm64 engine.** Extract `nanoattention-engine-0.1.0-macos-arm64.tar.gz` into a writable folder. Install [uv](https://docs.astral.sh/uv/), then run the following from that folder. First launch installs the locked Python dependencies. The archive includes the native engine and scheduler.

```sh
./nanoagent models fetch
./nanoagent serve
```

**Build from source.** Install the pinned native toolchain, then run these commands from the checkout. The target and draft require tens of gigabytes of local storage. Existing checkpoint directories can be supplied through `NANO_TARGET_DIR` and `NANO_DRAFT_DIR`. [Toolchain and build guide](docs/development.md)

```sh
make setup
make native
uv run --locked --extra inference nanoagent models fetch
uv run --locked --extra inference nanoagent serve
```

The default API base URL is `http://127.0.0.1:18767/v1`. Each operator gets a private API key. The local Studio discovers the last endpoint started with the same state directory. To use another port, pass `--port` to `serve`. Run `nanoagent doctor` for setup diagnostics and `nanoagent selftest` to verify bundled fixtures.

## Use an API or agent harness

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:18767/v1",
    api_key=os.environ["NANOATTENTION_API_KEY"],
)
result = client.responses.create(
    model="qwen4-35b-a3b",
    input="What is six times seven?",
    reasoning={"effort": "none"},
    store=False,
)
print(result.output_text)
```

```sh
export NANOATTENTION_API_KEY="$(uv run --locked nanoagent key)"
uv run --locked nanoagent pi -- --thinking off --print "List the files in this directory."
```

See the [API and compatibility reference](docs/api.md) for authentication, streaming, tool history, backpressure and request tracing. The [evaluation guide](docs/evaluation.md) describes the bundled GSM8K, agent, code and long-horizon suites.

## Project and evidence

| What you need | Where to look |
| --- | --- |
| Product, users, workflows, release readiness | [Product report](docs/product-report.md) |
| Architecture, memory, experiments and limitations | [Technical report](docs/technical-report.md) |
| Requirements, issue queue, milestones and acceptance criteria | [Project board](project/STATUS.md) |
| System boundaries and design decisions | [Architecture](docs/architecture.md) |
| Build, test, package and reproduce results | [Development guide](docs/development.md) |
| Security model and private reporting | [Security policy](SECURITY.md) |
| Contribution and review workflow | [Contributing](CONTRIBUTING.md) · [Community conduct](CODE_OF_CONDUCT.md) · [Changelog](CHANGELOG.md) |

Original project code uses Apache-2.0. Vendored sources, datasets and the typeface retain their respective licenses. Model weights are downloaded separately. [License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
