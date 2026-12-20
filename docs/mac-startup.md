# From Mac detection to a ready engine

This page describes EvonWork 0.8.0. The [signed installer checks](../website/public/releases/v0.8.0.json) cover startup and usability. A short startup check cannot establish sustained throughput.

## Start here

Open **Server → Model setup** and keep **Automatic**. Review the detected
Mac, the memory left for apps and the download size. Confirm preparation
once. Later, **Start engine** reuses the verified setup if its inputs still
match. A changed configuration can require a fresh review. A connected
download is a separate step. With the selected weights installed,
`evoninfer serve` discovers a local profile offline.

| Installed RAM | Default engine limit | Weights and execution | Context | Why |
| --- | ---: | --- | ---: | --- |
| 16 GiB | 12 GiB | IQ1_S, Metal, 64 MiB Splash PLE, 512-token prompt batches, compact prefill | 16,384 | Leave 4 GiB for the system and reuse stable agent instructions. |
| 32 GiB | 24 GiB | IQ2_XXS, Metal, 64 MiB Splash PLE, 256-token prompt batches | 16,384 | Use higher precision with disk-backed n-gram rows. |
| 64 GiB | 48 GiB | MLX Q4, Metal and DFlash2 | 32,768 | Use the draft with a smaller context and keep 16 GiB outside the engine. |
| 96 GiB | 72 GiB | MLX Q4, Metal and DFlash2 | 65,536 | Include the matched draft when both memory caps allow it. |

These are initial choices for compatible readers and GPUs. [Choose a use case](model-setup.md#pick-a-use-case) to review alternatives, including experimental 32K disk-backed readers on supported Macs. Lower precision
can change tool selection and arguments. Check representative tasks before
sharing the server. The [hardware matrix](performance/mac-hardware-matrix.md)
covers intermediate capacities. CPU fallback on IQ1_S uses smaller batches
and lacks Metal optimizations. A 12 GiB process limit on a larger Mac does
not select the physical 16 GiB defaults.

## What you can change

- **Automatic** uses installed memory, GPU capability, reader features and
  the effective engine and Metal limits. A missing compact kernel leaves
  joined tails available on a prefill-capable reader. An older reader
  without those features uses ordinary prefill.
- **Compact** explicitly selects the validated IQ1_S Metal path. Short tool
  continuations share GPU work and reuse exact checkpoints. First launch
  requests up to 3 GiB of bounded read-ahead on the transformer shard only,
  subject to memory pressure. The first real task can populate the cache.
- **Standard** disables compact prefill, joined tails and disk prefix
  snapshots. A zero disk cache limit disables new snapshots while retaining
  eligible compute optimizations. Existing snapshots remain until eviction
  or removal. [Storage, privacy and deletion](performance/qwen-prefill.md#storage-and-privacy)
  explains caller isolation, integrity protection and why the files need
  local access controls.
- **Recirculation** is an explicit experiment for IQ1_S Metal with Splash.
  Each position runs twice. The first pass produces logits and the replay
  changes state available to later positions. This serial path slows
  prefill and disables disk prefix reuse. It has no demonstrated quality
  gain. [Method and controls](performance/qwen-code-locality.md#optional-recirculation-in-the-source-build)

The equivalent launch flags are `--gguf-prefill auto`, `--gguf-prefill compact`,
`--gguf-prefill standard` and `--gguf-recirculation`. Select one. A deliberate
model path or setup recipe takes precedence over bare-command discovery.
Explicit unsupported combinations fail with a reason. Changing the
kernel does not grant an API client control over the worker.

## When the draft runs

On fresh installs the 64 GiB tier selects Q4 with DFlash2 at a 48 GiB
effective limit. A smaller engine or Metal budget falls back to Q4 alone
when it still fits. Choose **Use recommendation** to update an existing setup.
Bare `serve` can use an offline Q4 install without a complete local draft.
The report flags the missing draft. A failed digest check still blocks startup.
Use `--no-draft` to opt out deliberately.

The standard native server adapts speculation separately for tool and chat
requests in each resident conversation. Two eligible responses with at least
32 proposals each, less than 25% accepted and verification GPU time at least
half of decode time trigger two single-token requests before another probe.
These thresholds are heuristics. Requests with explicit verification limits,
lookup or hint settings retain their own policy. Warning-level memory pressure
also selects single-token steps. Critical pressure still blocks requests.
Single-token steps keep the draft loaded and avoid proposals. They do not
reclaim its weights. The throughput profile and compiled archives retain
their own policies.

The startup report shows whether adaptive control is enabled. The request
metric `draft_policy` distinguishes `adaptive`, `memory-pressure`,
`low-acceptance` and `explicit-or-tool`. Inspect the proposal counters to
see how many tokens were actually proposed and accepted.

## How to read the result

1. The wizard checks the hardware, model size, storage, context and limits.
   A preflight can run without loading the model.
2. The server reserves its listener. A private, temporary loopback endpoint
   tests the same backend with a fresh credential and isolated usage store.
   The ordinary request loop starts only after qualification.
3. The probe requires the streamed answer `42`, a complete end marker, a
   graded tool call and a fresh receipt on the same runtime generation.
4. A local report records the build, generation, active settings, warnings,
   first-token latency and measured peak when available. A skipped check
   remains visible. A running-endpoint test cannot certify uninspected files.
   Open **Reports** to check whether a result matches the running instance.
5. A failed probe, critical memory pressure at qualification or inability
   to save the startup report blocks admission. The setup wizard keeps
   its last verified selection. An in-place restart releases the idle model
   before testing the replacement. A failed replacement leaves the old
   listener and configuration available to reload. The next login or
   crash recovery tests the new process again.

The owner can compare `startup.report_id` and `runtime_id` on
`/nano/diagnostics` with the exported report. The setup wizard also saves
a separate report covering file preparation. Live prefix reads, writes and
failures appear under `agent_prefix`. A cache switch alone cannot prove a hit.

## Extending the profiles

The [catalog](../src/evoninfer/data/mac-hardware.json) holds ordered memory
floors, weights, draft and context choices. Its `paged_readers` entries
specify row capacity, microbatch and the exact RAM sizes eligible for the
compact default. Update the fixture digest after an intentional catalog
change. [Selection](../src/evoninfer/mac_profiles.py) checks hardware and
budget before [reader admission](../src/evoninfer/paged_model.py) checks
capability markers and conflicts. Extend the supported reader code and its
tests before adding a new format. Catalog data cannot execute arbitrary code.
Benchmark arms use explicit study settings, isolated from ordinary launches.

Test all four tiers, missing markers, cache denial, profile changes, stale
receipts and failed admission. Run `make lint test ui-lint`. For the physical
16 GiB performance protocol see [the prefill study](performance/qwen-prefill.md).
