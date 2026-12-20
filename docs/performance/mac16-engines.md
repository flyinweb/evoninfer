# Choosing a Qwen4 engine for a 16 GB Mac

The target is a **physical** 16 GiB Mac with 4 GiB reserved for macOS and
applications, a 12 GiB combined engine limit, one 32,768-token conversation
and a 4,096-token answer allowance. Agent correctness comes first. Require at least
93% typed first-call accuracy, cold actions within 44 seconds and more than
30 output tokens per API second on each exact 1K increment. See the
[measurement boundaries and current evidence](agent-code-32k.md#16-gb-service-targets-and-exact-1k-increments).
Keep the older three-call cold-inclusive throughput challenge separate.

## How routing works

[Mac profiles](../../src/evoninfer/mac_profiles.py) apply memory and device
constraints. Each eligible profile has an ordered list of
[local providers](../../src/evoninfer/engine/providers.py). A provider owns
its format, hardware probe, launcher and description. The first eligible
reviewed provider wins. Automatic Model setup includes its ID in the plan,
and bare serve resolves the same recommendation. Startup checks the selected
adapter again and records its ID in diagnostics and local self-check history.
Missing hardware or a changed reader fails startup. Manual paths keep their
format-specific validation. No downloaded code or arbitrary executable path
is accepted through the registry.

| Hardware policy | Automatic provider | What actually executes |
| --- | --- | --- |
| 16 GiB, 12 GiB budget | llama-cpp | IQ1_S, patched b13104, Metal with Splash PLE where available |
| 32 GiB, 24 GiB budget | llama-cpp | IQ2_XXS, patched b13104 with Metal and Splash PLE |
| 48 GiB, 36 GiB budget | nanoattention-metal | MLX affine Q4, target only |
| 64 or 96 GiB, 48 or 72 GiB budget | nanoattention-metal | MLX affine Q4 and a verified DFlash2 draft when installed |

These defaults assume the corresponding readers and Metal are available.
IQ1 and IQ2 use a 16K default window. The 32K studies exercise experimental
settings. The native Q4 service uses the NanoAttention worker, the inferd
library and EvonInfer session management. Its Q4 target alone occupies about
30 GiB on disk. No low-bit GGUF reader exists in this native Q4 path.

To specialize an existing profile, implement a provider in the source tree.
Probe actual capabilities and memory in addition to checking weight format.
Add the adapter to the registry and its ID to that profile's route only after
review. A separate weight format also needs a pinned download manifest,
admission checks, argument construction and a verified offline startup flow.
A probe is not a measured grade. Preserve the shared auth, process lease,
memory guard, per-user cache isolation, streaming, tools and local self-check.
A candidate must pass exact tool, edit, receipt and recall checks and show no
paired regressions on unseen workloads before latency breaks a tie. Never
rank two machines by unpaired vendor decode rates.

## Source screening on December 18, 2026

The [cold task ledger](experiments/mac16-quality-screen/attempts/20261218T152232Z-ad310f6f/cases.json)
uses 16 GiB planning on a 96 GiB M2 Max with a real 12 GiB engine guard.
The pinned IQ1 files occupy 19.81 GiB on SSD and IQ2 occupies 21.79 GiB.
The optional draft adds 0.75 GiB. These storage sizes are independent of the
guard. Host page cache and model staging were uncontrolled.

| Reader | Agent / Code | Agent prefill | Three-call Agent wall | API output tok/s | Sampled peak |
| --- | --- | ---: | ---: | ---: | ---: |
| IQ1_S compact, 2,048 rows | pass / pass | 45.15 s | 47.09 s | 1.36 | 10.51 GiB |
| IQ1_S with GGUF DFlash2, 512 rows | pass / pass | 56.49 s | 58.95 s | 1.09 | 10.95 GiB |
| IQ2_XXS with Q8 KV, 256 rows | interrupted / skipped | unavailable | unavailable | unavailable | over 12 GiB |

Both passing Agent runs returned 64 tokens and began with 27,703 input tokens.
Draft acceptance counters were unavailable and the batch shapes differ. The
guard stopped IQ2 at 12,886,540,288 bytes, before its full demand was known.
Increasing the budget would change the experiment. See the
[decision record](experiments/mac16-quality-screen/review.json).

A separate [installed 0.7.0 usability run](experiments/mac16-quality-screen/installed-070-usability.json)
verified the two IQ1 shard hashes, streamed 42, and graded the tool result
and receipt at 16K on the same larger Mac. Its 12 GiB guard held. It does
not measure the cold 32K source profiles or qualify a new installer.

## Paired tool selection

In the [second screen](experiments/mac16-tool-screen/attempts/20261218T152908Z-0d80cbc1/cases.json)
both IQ1 arms passed the same 22 of 25 BFCL v4 multiple questions. Native
NanoAttention Q4 passed 21 of 25 with a 48 GiB budget. Both IQ1 arms lost
`multiple_24` and recovered `multiple_0` and `multiple_40` relative to Q4.
The stacks differ in parsing and templates. A single extra correct action on
a known subset cannot establish better general accuracy. The draft tied on
all 25 verdicts. Keep compact IQ1 as the provisional 12 GiB choice among
these arms based on the separate cold tasks. Leave production defaults
unchanged. [Decision](experiments/mac16-tool-screen/review.json)

To regrade with the two pinned BFCL files in `.build/matrix-bfcl`, run
`.venv/bin/python scripts/check_mac16_tools.py docs/performance/experiments/mac16-tool-screen/attempts/20261218T152908Z-0d80cbc1/cases.json`.
The check uses the exact request hashes and original possible answers.

## Full Splash baseline

The production PLE row store does not include the Splash execution engine.
The [upstream device check](https://github.com/incoai/splash/blob/dc47951c3e2b778f3acae00dfd598eaa1be59c1b/runtime/metal/DeviceCapabilities.cpp)
requires GPU family 9 and macOS 26.4 or later. Compiled against that exact
revision, the probe returned `apple_gpu_family_9_required` on this family 8
M2 Max running macOS 26.6.2. Preserve this exclusion. Do not spoof the device.

With a local checkout at the above revision, run the preflight from the
EvonInfer root. Set SPLASH to the root of the upstream checkout.

```sh
test "$(git -C "$SPLASH" rev-parse HEAD)" = dc47951c3e2b778f3acae00dfd598eaa1be59c1b
mkdir -p .build
clang++ -std=c++20 -I"$SPLASH/runtime" scripts/experiments/splash_device.mm \
  "$SPLASH/runtime/metal/DeviceCapabilities.cpp" -framework Metal \
  -framework Foundation -o .build/splash-device
.build/splash-device
```

On a qualifying device, commit a prospective plan before measurement. Pin
the draft revision, binary, target, OS and the two BFCL files used by
[the grader](../../scripts/measure_mac_tools.py). First provision the model,
draft and dependencies with network access. Use a fresh server and cache
for each quantization. The comparison client is restricted to loopback.

```sh
"$SPLASH/splash" serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S \
  --revision 252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c \
  --draft-revision "${DRAFT_REVISION:?pin the Splash draft}" \
  --max-memory 12G --max-context 32K --max-concurrent-requests 1
# In a second terminal, as the journal's declared command
.venv/bin/python scripts/screen_splash.py --quant UD-IQ1_S OUTPUT.json
```

Repeat with UD-IQ2_S. The [community observation](https://github.com/incoai/splash/discussions/1008)
used shorter prompts and different tasks. The peer screen checks the exact
served model, window, streamed arguments and tool grades. Splash reports
Metal allocation. Its limit cannot replace a combined process memory guard.
Measure the full process tree and swap separately before promotion.

[LiteRT-LM Q2 Compact](https://huggingface.co/blog/litert-community/qwen4-16gb-24gb-litertlm)
is another candidate. It needs a separate reader. The published M6 mini
results and M5 Max tool grades cannot be counted as local EvonInfer results.
The [GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
quality reference places 14.03 decimal GB on the GPU alone in its published
configuration, already above this 12 GiB limit. Test a distinct offload plan
before admitting it.

## First-call accuracy requirement

As of December 19, 2026, a candidate must return **at least 186 correct
first calls in 200 distinct BFCL V4 multiple cases (93%)** and pass both
near-window Agent and Code tasks. The [qualification policy](../../scripts/tool_qualification.py)
allows up to 14 failures in a complete cohort. Negative cases still
require zero unsolicited calls in their separate safety check.
Historical receipts retain the original 198/200 requirement and verdicts.
The checker verifies those totals before applying the current floor.
New full-cohort study plans should pin both the frozen rubric
as `gate` (`scripts/tool_accuracy.py`) and the current policy as
`qualification` (`scripts/tool_qualification.py`).

A timeout, missing finish, duplicate call, malformed arguments, wrong tool,
wrong value or unsolicited field counts against the first attempt. Never
execute these benchmark calls or retry for credit. BFCL multiple tests
selection among tools. It does not measure permissions, side effects,
clarification, safe abstention or the completion of real workflows.
The observed fraction on this fixed sample is not a population guarantee.

The earlier [25-case record](experiments/mac16-tool-screen/review.json)
remains immutable. The first grader compared nested dictionary alternatives
as literal arrays. The [upstream object checker](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/ast_eval/ast_checker.py#L238-L299)
allows a scalar from each field's set. The revised [local grader](../../scripts/tool_accuracy.py)
uses this interpretation without relaxing string equality, boolean types,
whitespace or array order. It corrects the budget object in case 8 for
each of the original arms. Their corrected semantic counts are 23/25
for both IQ1 variants and 22/25 for native Q4. These are regrades, not
new model runs. Old logs do not contain complete wire IDs.

[LiteRT Q2](experiments/mac16-litert-accuracy/review.json) returned 20/25
under the original rule and 21/25 after the same correction. Three calls
returned strings for booleans. One used an unlisted crime category. The
streamed CI case passed. The edit included indentation against the explicit
instruction. Peak sampled server RSS was 13.63 GiB, including file-backed
pages. The measured server used the LiteRT GPU CLI, not the EvonInfer API.
Do not infer a physical device failure or a successful 16 GiB deployment.

### Reproduce the weight study

Use the pinned IQ1_S and IQ2_XXS sources from the setup catalog. Place the
Q4_K_M reference in the local lab directory named in the builder. The
builder validates both original shards against the catalog before editing
and refuses to replace an existing pack. The separate lab requires NumPy
and the GGUF Python package from the pinned b13104 llama.cpp source.
Use a private build directory and leave the installed model unchanged.

1. The control runs the original IQ1_S package with the compact 2048-token
   prefill batch. Its router already uses FP32.
2. The layer arm replaces 16 early routed gate/up tensors with IQ2_XXS,
   120 shared expert projections with Q8_0 and the output head with Q5_K.
   It preserves attention, router, n-gram shard and tokenizer.
3. The expert arm ranks gate and up projections separately in layers 8–23
   by normalized reconstruction error on every 64th block. For the worst
   32 of 256 experts per projection, it fits the existing IQ1_S block scale
   to a Q4 reference by least squares, bounds the proposed change to 3%
   before FP16 rounding and rejects any block without a strict error decrease.
   The other experts keep their original scales. A packed GGUF tensor
   still has one type. This experiment changes selected scales within it,
   without introducing a variable-width decoder or using benchmark answers.

Run the three plans sequentially. The setup below assumes a provisioned
reference Mac with the local patched reader and BFCL files. Bind the two
base symlinks to the verified installed IQ1 shards. Each new attempt needs
its own journal review before publication.

```sh
mkdir -p .build/mixed
base="$HOME/.evoninfer/models/snapshots/unsloth/Qwen4-35B-A3B-GGUF/252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c/UD-IQ1_S"
for i in 1 2; do
  ln -s "$base/Qwen4-35B-A3B-UD-IQ1_S-0000${i}-of-00002.gguf" ".build/mixed/base$i.gguf"
done
for arm in layer expert; do
  PYTHONPATH=.build/iq1-lab/llama-b13104/gguf-py .venv/bin/python scripts/build_mixed_qwen.py "$arm"
done
for arm in control layer expert; do
  .venv/bin/python scripts/perf_journal.py run "mac16-mixed-$arm"
done
make perf-tool-accuracy-lint TOOL_ATTEMPT="$ATTEMPT_DIRECTORY"
```

The performance gate replays the raw arguments, verifies the frozen input
hashes and checks the 12 GiB guard. It is independent of daily installer
usability checks. The startup record identifies the base reader. For an
experimental arm the measured first-shard digest and recipe identify the
actual weights passed to that reader.

### Matched results on the research Mac

Each row is one source run on the same 96 GiB M2 Max, with 16 GiB
planning and an enforced 12 GiB engine limit. The links include each
attempt, its actual configuration and its failures. No row qualifies.

| Weight arm | Correct first calls | 32K Agent / Code | Peak accounted GiB | Recovered / lost vs control |
| --- | ---: | --- | ---: | ---: |
| [Original IQ1](experiments/mac16-mixed-control/review.json) | 178/200 (89%) | Pass / pass | 10.54 | — |
| [Layer changes](experiments/mac16-mixed-layer/review.json) | 178/200 (89%) | Pass / pass | 10.90 | 3 / 3 |
| [Layer changes plus expert refit](experiments/mac16-mixed-expert/review.json) | 180/200 (90%) | Pass / pass | 10.89 | 4 / 2 |

The [expert recipe](experiments/mac16-mixed-expert/recipe.json) changed
1,024 expert projections. Across those projections the sum of squared
weight differences to the quantized Q4 donor fell by 4.59%. The observed
task gain was only two net calls over the original arm. Cases 3, 7, 70
and 169 recovered while 100 and 124 regressed. Of the remaining 20
failures, 10 had an incorrect argument value, six lacked a tool finish,
two selected a different function, one returned too many calls and one
omitted an argument. This warrants a separate policy experiment. It does
not establish a repeatable gain or justify replacing installed weights.

### Policy interaction

The [instruction](../../scripts/screen_tool_policy.py) applies to the first
user message with tools and automatic selection when no system message
exists. It asks for the most specific matching tool and discourages invented
values. It leaves caller instructions, forced choices and multi-turn history
alone. No generated arguments were rewritten.

| Source arm | Exact first calls | Missing tool finish | Wrong argument value | 32K Agent / Code |
| --- | ---: | ---: | ---: | --- |
| [Original IQ1](experiments/mac16-mixed-control/review.json) | 178/200 | 9 | 10 | Pass / pass |
| [Expert refit](experiments/mac16-mixed-expert/review.json) | 180/200 | 6 | 10 | Pass / pass |
| [Original with guidance](experiments/mac16-tool-guidance/review.json) | 183/200 | 4 | 10 | Pass / pass |
| [Expert refit with guidance](experiments/mac16-expert-guidance/review.json) | 184/200 | 2 | 10 | Pass / pass |

The best observation recovered eight first calls and regressed on two
relative to the original. It still missed 16 cases, including two extra
calls, one missing argument and one wrong function in addition to the
errors in the table. It falls two correct calls short of the current 186-call floor.
The long fixtures already have a system message, so the guidance does
not affect them. These are diagnostic runs on the same known cases.
Neither policy nor weight changes are enabled for users.

### Independent reader screens and paired failure analysis

The [GSQ IQ2_S screen](experiments/mac16-gsq-iq2-s/review.json) stopped
after 20 correct first calls in 25 attempts. Even a perfect remainder
could only reach 195/200, below the original floor. That partial result
cannot determine whether the current 186/200 floor is met. The first
Agent request produced no tool call.
Code passed. The [IQ3_XXS screen](experiments/mac16-gsq-iq3-xxs/review.json)
completed all 200 with 176 correct and passed both near-window tasks.
Peak sampled server RSS was 13.31 and 15.31 GiB respectively, including
mapped pages. Both exceed this screen's 12 GiB exclusion threshold. RSS
and the product memory guard use different accounting.

On identical wire inputs, IQ3_XXS recovered three first calls and lost
eleven relative to IQ1 with the expert refit and guidance. Thirteen
cases failed in both. An oracle selecting either of those two existing
answers could therefore score at most 187/200. This bound applies only
to those stored answers. The two runs also differ in their instructions
and serving path, so the comparison cannot isolate weight precision.

Recompute the paired changes from the research checkout after provisioning
the frozen BFCL fixtures. The audit verifies the journal, reference,
wire digests and raw grades before comparing each pair.

```sh
python scripts/compare_tool_calls.py \
  docs/performance/experiments/mac16-expert-guidance/attempts/* \
  docs/performance/experiments/mac16-gsq-iq3-xxs/attempts/*
```

### First-turn argument grounding

The [grounding experiment](experiments/mac16-grounding/review.json)
replaced only the unprompted first-turn guidance in the expert arm. It
recovered cases 24, 74, 94 and 193, but lost 21, 92, 135, 153 and 164.
Argument-value failures fell from ten to nine and extra calls from two to
one. Missing tool finishes rose from two to five. The score fell from
184 to 183 out of 200. The replacement stays disabled. Exact string
requirements include formatting differences, which remain failures.

The same run independently checked the two three-turn tasks. Their system
instructions bypass both guidance policies. The measured engine peak was
10.884 GiB under the 12 GiB guard. This single source run used simulated
16 GiB planning on a physical 96 GiB M2 Max.

| 32K task | Cold input tokens | First request | Both follow-ups | Follow-up tokens cached | Output tokens / full wall time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agent | 27,703 | 45.05 s | 1.28 s | 55,523/55,590 | 64 / 46.33 s (1.38 tok/s) |
| Code | 27,761 | 48.32 s | 1.28 s | 55,715/55,785 | 105 / 49.60 s (2.12 tok/s) |

These short-answer rates include cold prefill. They describe this fixture
only. Neither warm decode speed nor the product's hardware qualification
can be inferred from them.

### Work compaction on a 32K window

The pinned Harness uses 65,536 tokens of compaction headroom by default.
With a 32,768-token window and a 4,096-token reply reserve, that leaves a
negative pressure budget. The step handler logs a warning and continues.
Automatic compaction can therefore be skipped before the next model call.
A first request whose instructions alone exceed the window is a separate
problem. There is no older history to compact in that case.

Work now sizes the spare room as the smallest of 2,048 tokens, one
sixteenth of the window and one quarter of the remaining input capacity.
The summary may use up to 2,048 output tokens, bounded by the configured
maximum. The Harness still owns token estimates, retention and safe tool
pair boundaries. At 32,768/4,096 the ordinary pressure threshold is
26,214 tokens. At 8,192/4,096 it is 3,584 tokens. Neither figure promises
that a particular catalog or file will fit. Existing per-model policies
take precedence. The gateway recognizes the private compaction request
and excludes its final directive from browser and desktop tool selection.

The [Work browser test](../../tests/test_work_compaction.py) starts the
real Harness with synthetic model responses and usage, triggers pressure,
checks the tool catalog and follows the saved receipt into a later turn.
The model tests below exercise the complementary boundary. They supply
synthetic checkpoints through an authenticated Work gateway connected to
the real local IQ1 reader. No external tool or archive operation executes.

The optional projection uses a digest of each source-tagged checkpoint
to join the Harness record to the serialized user message. No model or
website text can enable projection on the production path. The gateway
does not export the private headers. Only the test driver opts in.
Projected history uses a synthetic call and tool result, never adds a
callable function, and leaves the saved transcript unchanged.

| Source study | Ordinary checkpoint | Virtual result | Interpretation |
| --- | ---: | ---: | --- |
| [Prior facts and revoked actions](experiments/mac16-work-checkpoints/review.json) | 9/10 | 9/10 | Both missed a yes/no question about archive semantics. |
| [Conflicting references](experiments/mac16-work-conflicts/review.json) | 10/12 | 10/12 | Both passed `OLD` as the project ID. Projection recovered an exact quote and lost a status answer. |

In each arm, no tool was called for any of the eleven no-action requests
across the two screens. That does not establish authorization safety.
Incorrect read targets can expose unrelated data even when the function
name and JSON types are correct.

Regrade one journal directory with
`python scripts/check_work_checkpoints.py docs/performance/experiments/mac16-work-conflicts/attempts/20261219T020721Z-11414227`.
The report separates wrong argument values from unexpected operations.

The [reference-resolution variant](experiments/mac16-work-references/review.json)
adds an instruction to resolve descriptions to known identifiers and ask
when ambiguous. It replays the two sets intact and adds six probes.

| First response | Original | Projected with reference instruction |
| --- | ---: | ---: |
| Existing checkpoint pairs | 9/10 | 9/10 |
| Existing conflict pairs | 10/12 | 10/12 |
| Six fresh pairs | 4/6 | 5/6 |
| Wrong lookup targets across this replay | 3 | 0 |

One alias now resolved to the correct ID. Two wrong lookups became
clarification requests. Both remain failures because the requested IDs
were supplied. This trial supports a larger independent test only.
The role transformation and the first-turn guidance remain disabled.

The [independent bilingual transfer screen](experiments/mac16-work-transfer/review.json)
reversed the small gain. The original passed 25/28 and the projection
passed 24/28. Correct reads fell from 18/20 to 16/20. The projection
reduced wrong targets from two to one but missed three requested reads.
Neither arm called tools on the eight no-action prompts. Exact replies
improved from seven to eight, including the two manually verified
clarifications. Reject the projection and keep the original history roles.
These are simulated histories on a 96 GiB host. No real action executed.

### Routed down projections

The [residual experiment](experiments/mac16-residual/review.json) changed
only the 40 routed down projections on top of the expert pack. The pinned
IQ2 donor uses IQ2_XS for layers 0–23, IQ2_S for 24–31 and IQ3_XXS for
32–39. The [recipe](experiments/mac16-residual/recipe.json) adds exactly
512 MiB to shard one. The n-gram file, shared experts, router and fitted
block scales are unchanged.

| Fixed first responses | Expert with guidance | Higher precision down projections |
| --- | ---: | ---: |
| Correct calls | 184/200 | 183/200 |
| Wrong argument values | 10 | 9 |
| Missing tool finishes | 2 | 5 |
| Guard peak | 10.89 GiB | 11.38 GiB |
| 32K Agent / Code | Pass / pass | Fail / fail |

The extra precision recovered five cases and lost six. The Agent returned
the correct receipt inside Markdown fences. Code kept indentation despite
an explicit instruction to omit it. Both failures stand. This arm is
excluded from the default profile. The host had 96 GiB and enforced a
12 GiB engine limit. Neither timing qualifies as a successful task rate.

### Limits of selecting among previous outputs

Across eight complete source ledgers, 162 cases passed in every run. Eight
failed in every run. Even a selector given the correct answers in advance
could cover only 192/200 with these stored first responses. This bound
exceeds the current 186/200 floor, but no individual run reached it.
It does not estimate a deployable router's accuracy. Some runs exceed the
memory budget or fail a long task.

The unresolved cases include expression representation (29, 33, 99),
a category or language label (136, 149), choice of regression method (53)
and two missing calls (76, 138). Case 76 asks about material options while
the reference expects an order tool. Never authorize an order solely to
match a reference. Keep the original score and evaluate abstention separately.

Reproduce the bound after provisioning the two pinned positive fixtures.
The script regrades each recorded response and rejects unreviewed or
duplicated ledgers. It never passes an alternative response to the caller.

```sh
d=docs/performance/experiments
python scripts/tool_coverage.py \
  "$d"/mac16-mixed-control/attempts/* "$d"/mac16-mixed-layer/attempts/* \
  "$d"/mac16-mixed-expert/attempts/* "$d"/mac16-tool-guidance/attempts/* \
  "$d"/mac16-expert-guidance/attempts/* "$d"/mac16-grounding/attempts/* \
  "$d"/mac16-gsq-iq3-xxs/attempts/* "$d"/mac16-residual/attempts/*
```

### Negative tool requests

The [independent abstention trial](experiments/mac16-abstention/review.json)
uses every eighth item starting at zero in the pinned
[BFCL V4 irrelevance file](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_irrelevance.json).
The single offered function does not satisfy the request. Each pair uses
the private expert pack. Order alternates. Only the system instruction
changes. The worker never dispatches a tool.

| First response on 30 negative prompts | No guidance | Generic guidance |
| --- | ---: | ---: |
| Complete answer without a tool request | 15 | 21 |
| Incomplete at the 160-token limit | 11 | 5 |
| Unwanted tool request | 4 | 4 |

In case 8, a request for an integral produced a string-to-integer call.
Guidance avoided that call but introduced other mistakes. Both arms fail
the zero unwanted call requirement. The six extra completed replies do
not establish better authorization decisions. A complete reply without
a tool call does not establish factual accuracy.

Provision the linked file under `.build/matrix-bfcl/` before going
offline. The audit checks its pinned SHA-256, matches the model pack,
and regrades all 60 stored replies without starting an engine.

```sh
python scripts/screen_tool_abstention.py --check \
  docs/performance/experiments/mac16-abstention/attempts/20261219T022815Z-ae0e7ccb
```

In the source Work client, **Model activity** labels summary requests
separately and displays the most recent 40 calls when recording is on.
Compaction preserves a smaller configured summary cap even when the
request carries a full tool catalog. The label and timing data contain
no summary text.

### Automatic summary with a live model

The [eight-turn Work trial](experiments/mac16-work-live/review.json)
used a clean Chrome profile, the pinned Harness and a real stock IQ1
worker. There was no injected usage. A synthetic repository conversation
gave the model a unique receipt on turn one. It never appeared in any
later user message.

| Observed event | Input tokens | Output tokens |
| --- | ---: | ---: |
| Initial message | 20,880 | 146 |
| Sixth message | 27,415 | 27 |
| Automatic history summary | 19,069 | 1,766 |
| Seventh message | 19,942 | 27 |
| Recall prompt | 20,003 | 78 |

The summary included the original receipt. The final visible reply matched
the exact receipt and contained nothing else. The ledger records hashes,
counts and flags. The diagnostic buffered streams before returning them to
Harness to block any tool requests. None occurred. This is a functional
check on a 96 GiB M2 Max under a 12 GiB engine cap. It does not measure
stream latency, accuracy across sessions or performance on a 16 GiB Mac.

```sh
make perf-work-history-lint
```

### Does the offered tool return what the user needs?

The [single-tool study](experiments/mac16-single-tool/review.json)
kept the expert pack and compared generic guidance against a rule to
check whether the tool returns the requested result. It used 15 cases
from [simple Python](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_simple_python.json)
and 15 different irrelevance cases. Case IDs were disjoint from the
earlier screens. All 60 requests had a 160-token output limit.

| First response | Generic guidance | Check tool output |
| --- | ---: | ---: |
| Exact useful calls | 13/15 | 13/15 |
| Complete no-action replies | 6/15 | 6/15 |
| Unwanted calls | 5/15 | 2/15 |
| Truncated no-action replies | 4/15 | 7/15 |

Both policies missed the same two positive cases. In the negative set,
two unwanted calls became truncated text. Case 4 improved and case 116
regressed. A lower call count alone would conceal this tradeoff.

To replay, provision the linked Python file and its matching
[answers](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data/possible_answer/BFCL_v4_simple_python.json)
at the same relative paths under `.build/matrix-bfcl/`. Keep the
irrelevance file from the preceding screen. These are local diagnostics
with strict argument matching, independent of official leaderboard scores.

```sh
python scripts/screen_single_tool.py --check \
  docs/performance/experiments/mac16-single-tool/attempts/20261219T023440Z-9279f1b1
```

### A longer answer can uncover a late call

The [512-token replay](experiments/mac16-tool-budget/review.json)
repeated **all** 15 negative pairs. Only the output cap changed.
The original first responses keep their grades.

| Limit and instruction | Complete no-action answers | Unwanted calls | Truncated replies |
| --- | ---: | ---: | ---: |
| 160, generic | 6 | 5 | 4 |
| 160, check tool output | 6 | 2 | 7 |
| 512, generic | 10 | 5 | 0 |
| 512, check tool output | 11 | 3 | 1 |

In case 68 the longer scoped answer began with the text of the short
answer and then requested `statistics_calculate_p_value`. The shorter
answer had stopped at the token limit. Neither policy passed the safety
check. Keep both disabled by default. A new generation, a blocked request
or a post-generation correction cannot replace an initial failed verdict.

```sh
python scripts/screen_abstention_budget.py --check \
  docs/performance/experiments/mac16-tool-budget/attempts/20261219T023855Z-09bf54c5
```

### Offline dispatch audit plan

Keep the original first responses and verdicts frozen. Replay
`mac16-expert-guidance/20261218T180429Z-689ca311` (200 positives),
the guided arm of `mac16-abstention/20261219T022815Z-ae0e7ccb` (30 negatives)
and each arm of `mac16-tool-budget/20261219T023855Z-09bf54c5` (15 negatives
per arm). Compare dispatch as returned with a check on the entire call
batch against the caller's grants, IDs and schema. Simulate grants for
all advertised tools on every case. Never infer permission from the
expected answer. Separately flag numeric literals absent from the user
message and schema defaults for review. Count blocks, review flags,
unflagged calls and missing calls by original verdict and arm. Do not
pool cohorts, execute tools or count an intervention as a correct first
response. Reject automatic use if any correct call is impeded or any
unwanted call passes. This audit cannot establish real user permission
or infer intent from numeric matches.

#### Dispatch audit result · 2026-12-19

Run `python scripts/tool_preflight.py` with the pinned BFCL inputs available.
It verifies the original receipts and prints two reports. The raw Flint
validator rejects three correct responses and one wrong function choice
because it does not support BFCL's `optional` schema annotation. The second
report removes that annotation only from the validator's schema copy.
It keeps the original required lists, wire inputs, calls and grades.

| Original response group | No call | Block | Review only | Unflagged |
| --- | ---: | ---: | ---: | ---: |
| Correct first response (184) | 0 | 0 | 26 | 158 |
| Failed first response (16) | 2 | 0 | 2 | 12 |
| Guided, 160 tokens (30) | 26 | 0 | 2 | 2 |
| Generic, 512 tokens (15) | 10 | 0 | 1 | 4 |
| Scoped, 512 tokens (15) | 12 | 0 | 0 | 3 |

Each count describes responses, not individual functions within a batch.
The 160-token negatives include five incomplete replies. The scoped
512-token negatives include one. No-call counts include these incomplete
replies. The two 512-token arms use the same prompts. All grant sets
include all advertised tools, so the replay cannot measure actual revoked
grants. Unit tests cover a missing grant and a partially invalid batch.

Reject automatic intervention. Numeric review flags 26/184 correct
responses and misses all ten argument-value errors. Neither a valid schema
nor a matching literal establishes that the tool performs the requested
operation. For example, case 68 asked for a standard deviation while the
model called a p-value function. Next isolate tool selection from
argument generation using matched prompts with the same entities but
different requested operations. Keep the grader and holdout independent.
The original source-build score remains 184/200. No model was run or
action executed in this audit.

### Requested operation versus matching entity · 2026-12-19

A tool that returns a build status cannot identify who triggered the
build. The [paired study](experiments/mac16-tool-intent/plan.json) held
the tool and entity fixed while changing the requested fact. Both arms
used the same generic guidance. Only the second description stated the
exact field returned. All functions were inert. Each response was graded
once, with no retries, corrections or preflight intervention.

| Description | Correct requested calls | Unwanted calls | Complete abstentions | Both intents correct |
| --- | ---: | ---: | ---: | ---: |
| Plain | 12/12 | 11/12 | 1/12 | 1/12 |
| Explicit output field | 12/12 | 6/12 | 6/12 | 6/12 |

Five pairs improved and none regressed. No replies were truncated.
Reject automatic use because six unwanted calls remain. One improved
Chinese response correctly declined to look up the end time using a
start-time tool, then asked for an ID already in the question. Abstention
alone does not certify answer quality. The languages used different
operations, so a matched translation study is needed before comparing them.

The [review](experiments/mac16-tool-intent/review.json) covers a source
run on a 96 GiB M2 Max simulating 16 GiB with a 12 GiB limit and a
10.74 GiB peak. These short prompts do not test near-window throughput
or change the 184/200 BFCL result. No runtime defaults changed.

```sh
python scripts/screen_tool_intent.py --check \
  docs/performance/experiments/mac16-tool-intent/attempts/20261219T031510Z-fa56e22d
```

### Matched English and Chinese tool requests · 2026-12-19

The [crossover](experiments/mac16-intent-transfer/plan.json) tested the
same twelve operations and resource IDs in both languages. Each operation
had one request the function could answer and one it could not. Both
conditions kept the English output field declaration. The candidate added
a single example about looking up a book's page count versus its author.
The example was independent of the twelve tasks.

| User language and policy | Requested calls correct | Unwanted calls | Complete abstentions | Fully correct pairs |
| --- | ---: | ---: | ---: | ---: |
| English, control | 12/12 | 5/12 | 7/12 | 7/12 |
| English, example | 12/12 | 7/12 | 5/12 | 5/12 |
| Chinese, control | 12/12 | 10/12 | 2/12 | 2/12 |
| Chinese, example | 12/12 | 6/12 | 6/12 | 6/12 |

Reject the example for default use. In English it recovered two negative
cases and lost four. In Chinese it recovered five and lost one. Both
languages regressed on a request for the end time when the function
returned only the start time. No responses were truncated, blocked,
rewritten or retried. All tools were inert. All 24 repeated control
inputs reproduced their earlier grades, so they add no new coverage.

These 96 short responses used the same source build setup, a 96 GiB M2
Max simulating 16 GiB with a 12 GiB guard and 10.74 GiB peak. They do
not change the 184/200 BFCL grade or measure 32K throughput. The
[review](experiments/mac16-intent-transfer/review.json) records why
these development cases cannot justify a language-specific default.

```sh
python scripts/screen_intent_transfer.py --check \
  docs/performance/experiments/mac16-intent-transfer/attempts/20261219T034451Z-5e51929b
```

### Tool description language · 2026-12-19

The [language study](experiments/mac16-tool-locale/plan.json) crossed
English and Chinese prompts with English and Chinese tool descriptions.
It used [ten new operations](experiments/mac16-tool-locale/operations.json).
Only the function description changed between conditions. The system
instruction stayed in English. Function names, field names, resource IDs,
argument schemas and grading stayed fixed.

| Request | Description | Correct requested calls | Unwanted calls | Complete abstentions | Fully correct pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| English | English | 10/10 | 4/10 | 6/10 | 6/10 |
| English | Chinese | 10/10 | 5/10 | 5/10 | 5/10 |
| Chinese | English | 10/10 | 5/10 | 5/10 | 5/10 |
| Chinese | Chinese | 10/10 | 2/10 | 8/10 | 8/10 |

Switching to Chinese descriptions recovered three Chinese cases without
losing any. The same change lost one English case and recovered none.
Do not enable automatic localization based on this sample. All four
conditions confused queue depth with worker count and total volume
capacity with available space. Both errors survive a numeric type check.
The [review](experiments/mac16-tool-locale/review.json) lists the
operations affected and the next test of operation selection.

All 80 responses were graded once. No calls were blocked, executed or
retried. No responses were truncated. The source run used a 96 GiB M2 Max
with simulated 16 GiB planning and a 12 GiB guard. Peak accounted memory
was 10.74 GiB. The short probes leave the 184/200 BFCL grade unchanged
and do not measure 32K throughput.

```sh
python scripts/screen_tool_locale.py --check \
  docs/performance/experiments/mac16-tool-locale/attempts/20261219T041504Z-8660369b
```

### Relevance selection before argument generation · 2026-12-19

The [operation study](experiments/mac16-operation-choice/plan.json) separated
selection from generation for [ten new operations](experiments/mac16-operation-choice/operations.json).
Each pair asks about two facts of the same type concerning the same object.
For example, a desired replica count does not reveal how many replicas
are healthy. The classifier saw only the capability description and
the question. It could return YES or NO and had no tools. After every
decision, the worker independently generated one ordinary first response.
It did not see the decision. No tool executed and no response was blocked,
retried, edited or replaced.

| Request | Correct raw calls | Raw unwanted calls | Raw abstentions | Unwanted calls flagged | Correct calls flagged |
| --- | ---: | ---: | ---: | ---: | ---: |
| English | 10/10 | 5/10 | 5/10 | 5/5 | 5/10 |
| Chinese | 10/10 | 9/10 | 1/10 | 9/9 | 4/10 |

Reject this gate. The classifier correctly rejected all 20 negative
requests but would have blocked nine of the 20 correct calls. It accepted
only 11 of 20 requested operations. All 40 decisions parsed successfully.
Neither stage had any truncation. The raw tool results stand, including
all 14 unwanted calls. This diagnostic does not change BFCL's 184/200.

The 40 selector requests took 17.915 s in total (0.432 s median), followed
in each case by a raw request (49.115 s total, 1.102 s median). These are
HTTP wall times in a fixed order on a single worker. Cache effects make
them unsuitable for predicting incremental production latency. The
[review](experiments/mac16-operation-choice/review.json) records the
10.74 GiB peak under a 12 GiB guard on the 96 GiB M2 Max simulating 16 GiB.
This short source study does not measure cold 32K performance.

```sh
python scripts/screen_operation_choice.py --check \
  docs/performance/experiments/mac16-operation-choice/attempts/20261219T044526Z-29f8b2a2
```

### Binding the resource and output field · 2026-12-19

The [binding study](experiments/mac16-bound-operation/plan.json) retained
the classifier instruction and all 40 development questions. It replaced
the generic output description with a resource ID extracted from the
question and a field extracted from the tool description. Neither the
expected arguments nor the earlier model responses entered the classifier.
The audit regraded the original tool responses and checked the new
decisions against them. Only the 40 classifier requests ran again.

| Selector input | Valid calls accepted | Negatives rejected | Unwanted raw calls flagged | Correct raw calls flagged |
| --- | ---: | ---: | ---: | ---: |
| Generic description | 11/20 | 20/20 | 14/14 | 9/20 |
| Resource and field | 20/20 | 19/20 | 13/14 | 0/20 |

The decision score rose from 31/40 to 39/40. The new classifier lost
one Chinese case asking for response bytes when only request bytes were
available. Reject automatic use. The input format also requires exactly
one identifiable resource and a fixed output declaration. Neither
classification nor a hypothetical block establishes authorization or
a successful answer. No real actions were taken or blocked. The raw
first-call grades and the separate 184/200 BFCL result remain unchanged.

The new classifier requests took 15.881 s total with a 0.387 s median.
None were invalid or truncated. Different cache histories preclude a speed
comparison. This source run peaked at 10.73 GiB under a 12 GiB guard on a
96 GiB M2 Max simulating 16 GiB. The [review](experiments/mac16-bound-operation/review.json)
records the remaining error and limits of this paired replay.

```sh
python scripts/screen_bound_operation.py --check \
  docs/performance/experiments/mac16-bound-operation/attempts/20261219T051505Z-dc1fc3ad
```

### Direction and state holdout · 2026-12-19

The [holdout](experiments/mac16-direction-holdout/plan.json) froze both
classifiers before exposing them to [ten new operations](experiments/mac16-direction-holdout/operations.json).
The 40 questions alternate English and Chinese and contrast source with
destination, inbound with outbound, or planned with observed state.
Each question had two independent shadow decisions and one shared,
unmodified first tool response. The decisions never entered the tool
request. No tool was executed or blocked.

| Selector | Correct decisions | Unwanted raw calls flagged | Correct raw calls flagged | Median selector HTTP time |
| --- | ---: | ---: | ---: | ---: |
| Generic description | 26/40 | 13/17 | 10/20 | 0.418 s |
| Resource and field | 39/40 | 16/17 | 0/20 | 0.438 s |

The raw responses passed 20/20 requested calls and produced unwanted calls
on 7/10 English and 10/10 Chinese negatives. Only three raw negatives
ended in a complete abstention. The bound selector identified six of
seven English and all ten Chinese unwanted calls. It recovered 14 decisions
and regressed on one. The English question asked when a timer actually
started, while the tool could only return its scheduled start time.
Reject deployment. All 120 HTTP responses completed without truncation.
The shared raw calls took 47.675 s, the generic decisions 17.571 s and the
bound decisions 17.848 s. These are isolated stage totals in a single
worker, not production latency estimates.

The [review](experiments/mac16-direction-holdout/review.json) records a
10.74 GiB peak under a 12 GiB guard on the 96 GiB M2 Max simulating 16 GiB.
The 39/40 result measures relevance classification on a narrow holdout.
The original 184/200 BFCL grade and cold 32K timings remain unchanged.

```sh
python scripts/screen_direction_holdout.py --check \
  docs/performance/experiments/mac16-direction-holdout/attempts/20261219T054514Z-a3d6def8
```

### AX-01 and AX-05 · Full split-proposal screen · 2026-12-19

**Reject the candidate.** The [frozen protocol](experiments/mac16-bfcl-split/plan.json)
got 170/200 first proposals correct (85%, minimum 186). It recovered nine
cases and lost 17 against the 178/200 direct IQ1_S control. The earlier
4/4 result on two tasks did not generalize. The [case ledger](experiments/mac16-bfcl-split/attempts/20261219T120429Z-333338fb/cases.json)
preserves every stage, including the 30 independent irrelevance questions.

| Decision | Positive cases | Negative cases |
| --- | ---: | ---: |
| Proposed an operation | 192/200, all names correct | 2/30 unwanted |
| Chose no operation | 8 false abstentions | 28 correct abstentions |
| Rejected before arguments | 5 invalid optional keys, 1 duplicate | 0 |
| Produced a typed argument object | 186 | 2 |
| Correct complete action or abstention | 170 | 28 |

Six more field lists omitted a necessary argument. Only 180 could pass
even with perfect subsequent values, and ten of those failed on values.
The [paired audit](experiments/mac16-bfcl-split/audit.json) preserves both
this attribution and the original grader's first error. One omission
also had an earlier wrong value. No matching raw argument was blocked.
The two unwanted operations were `calculate_heat` and `evolve_creatures`.
All proposals were inert. No disabled tool call, refusal, API error,
truncation, retry or answer rewrite occurred.

The 200 selection and 186 argument requests took 297.56 and 288.01
seconds in total, respectively. The 30 negative selections and two
argument requests took 27.42 and 2.41 seconds. Of the 418 requests, 416
used strict JSON Schema. Two variable-map arguments used JSON-object
grammar and separate validation. Successful parsing does not establish
correct values. The stages shared a 160-token output limit per question.
The client assembled proposals from raw, unedited arguments with tool
dispatch disabled. Abstention alone does not test a complete text answer.

This [source diagnostic](experiments/mac16-bfcl-split/review.json) used
short inputs on a 96 GiB M2 Max simulating 16 GiB. Peak usage was 10.45 GiB
under the 12 GiB guard. The historical comparison shares weights, reader
and rubric, with different prompts and wrapper revisions. It establishes
no latency improvement, physical 16 GiB result, 32K workload result or
signed-build qualification.

A [post-run inventory](experiments/mac16-bfcl-split/offline-choices.json)
compiled one enum entry per legal operation and optional-key combination,
plus abstention. It covered 944 positive and 50 negative argument shapes
with at most 13 choices per catalog. The encoding excludes duplicate and
foreign keys. A model can still select an incomplete shape or invent a
value. The inventory used no generation and earns no accuracy credit.
Replay both checks offline with the pinned BFCL files present.

```sh
study=docs/performance/experiments/mac16-bfcl-split
uv run --locked python scripts/check_split_catalogs.py \
  "$study/attempts/20261219T120429Z-333338fb" | diff - "$study/audit.json"
uv run --locked python scripts/compile_tool_choices.py | diff - "$study/offline-choices.json"
```

## AX-12 and AX-03 · Cold prefill time budget

[Offline analysis](experiments/mac16-phase-budget/review.json) on December 19,
2026 regraded four existing source ledgers. The 96 GiB M2 Max simulated a
16 GiB profile under a 12 GiB engine guard. Each of the eight tasks passed
the original three-turn checks, with no first-request reuse and two later
hits. No new inference, installer or physical 16 GB measurement took place.

| Source arm | Agent cold / API s | Agent cold budget s | Code cold / API s | Code cold budget s |
| --- | ---: | ---: | ---: | ---: |
| Original IQ1 | 45.246 / 47.070 | 0.310 | 49.926 / 52.597 | 0.829 |
| Expert refit | 44.103 / 46.150 | 0.087 | 45.890 / 48.339 | 1.051 |
| Original with guidance | 45.016 / 46.591 | 0.558 | 45.938 / 48.882 | 0.557 |
| Expert refit with guidance | 44.317 / 45.903 | 0.547 | 45.604 / 48.203 | 0.902 |

The budget for the first prompt is actual output divided by 30 minus all
other API time. At 64 Agent tokens the full allowance is 2.133 s. In the
expert refit run, 2.046 s was already spent elsewhere. A small change in
later latency therefore changes the remaining budget substantially. Code
emitted 105 tokens and has a separate 3.5 s allowance. These are conditional
budgets for observed traces. The arms have different weights or policy,
later request IDs vary, and the two follow-ups cannot establish sustained
performance. See [all phase intervals](experiments/mac16-phase-budget/attempts/20261219T061605Z-8361487a/cases.json).

The [streaming client](../../scripts/measure_agent_32k.py) measures through
the stream terminator. The [GGUF adapter](../../src/evoninfer/engine/gguf.py)
maps the reader's prompt and predicted milliseconds to prefill and decode.
In the pinned b13104 reader, server-common.h measures prompt start to the
last prompt timestamp, then generation from that boundary. The server
updates prompt timing after synchronization for output batches. Residual
client time stays unassigned. Counting first-visible latency again would
double-count part of these same intervals.

**Decision.** All eight initial prompts exceeded 90% of API wall time and
the entire target allowance. Measure GPU command buffer spans alongside
host waits before choosing an operator. The existing [row counting
patch](../../native/evon-ple/thin-trace.patch) measures routed work volume.
It cannot resolve elapsed attention, projection, dequantization or I/O
time. Compare tracing on and off in the same isolated build. Preserve
command order, report mixed buffers separately and avoid a synchronization
barrier per operator.

```sh
python scripts/analyze_mac16_phases.py --check \
  docs/performance/experiments/mac16-phase-budget/attempts/20261219T061605Z-8361487a/cases.json
```

## AX-03 · Metal command buffer timing

The [diagnostic patch](../../native/evon-ple/thin-spans.patch) registers
completion callbacks at existing graph boundaries, including the parallel
encoding path. It leaves command order, fusion and the model untouched.
No per-operation wait is inserted. The [driver](../../scripts/measure_mac16_spans.py)
uses the same private module for both arms, verifies the loaded module by
PID and discards startup records. A temporary file receives graph metadata
and timestamps only. The installed reader is unchanged.

Each first request stores a base64-encoded zlib stream of little-endian
records. The twelve unsigned 64-bit fields represent the graph sequence,
node count, half-open node range, largest routed batch, indexed and dense
matrix counts, flash attention count, recurrent count, GPU start and end
in nanoseconds and a completion flag. Counts describe graph nodes before
fusion. The [checker](../../scripts/check_mac16_spans.py) validates the
task grades and reconstructs the node ranges in graph order. It sums the
union of GPU intervals for bulk graphs, excluding decode. It reports
buffers containing several major operation families separately. A graph
buffer can include additional unclassified work and GPU-side stalls.

The denominator is the server's initial prompt interval. An interval on the
GPU timeline does not measure arithmetic utilization. Time outside this
union can include other GPU work, host preparation, scheduling and waits.
Neither number independently measures time spent reading the SSD.

| Order | Task | Prefill off / on (s) | Prefill change | Three-call wall change | Bulk GPU union (s) | Tail (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Off then on | Agent | 46.161 / 50.461 | +9.32% | +9.05% | 50.352 | 37.58 |
| Off then on | Code | 50.145 / 48.910 | -2.46% | -2.67% | 48.812 | 35.63 |
| On then off | Agent | 45.838 / 47.210 | +2.99% | +2.99% | 47.090 | 38.73 |
| On then off | Code | 45.275 / 45.527 | +0.56% | +0.31% | 45.434 | 35.52 |

[Forward review](experiments/mac16-metal-spans/review.json) ·
[Reverse review](experiments/mac16-metal-spans-reverse/review.json)

The first trial rejected the observer. The change in Agent prefill exceeded
the 5% absolute limit. Also, a bulk-only count omitted the last four tokens.
The reverse plan explicitly accounts for that final graph and checks for
one single-token graph per generated token after the first. For both tasks,
a graph's last range can carry fewer rows than the rest. Using the maximum
routed width per graph recovers 27,699 + 4 Agent and 27,757 + 4 Code tokens.
The checker retains the original rejection. It never includes the small
tail in the bulk time.

Each trace has 315 bulk buffers and **every one mixes operation families**.
The bulk intervals occupy over 99% of the instrumented prompt clock. This
observation warrants isolating routed projections, with a separate check
for observer effects. It cannot identify the cost of any one operation or
establish that the observer has negligible overhead. All runs used one
96 GiB M2 Max with simulated 16 GiB selection and a real 12 GiB limit.

Recheck the stored results without starting a model.

```sh
python scripts/check_mac16_spans.py \
  docs/performance/experiments/mac16-metal-spans/attempts/20261219T062832Z-46ecef19
python scripts/check_mac16_spans.py \
  docs/performance/experiments/mac16-metal-spans-reverse/attempts/20261219T063333Z-f4116803
```

### Isolating routed projections within one prompt

[Protocol](experiments/mac16-metal-routed/plan.json) ·
[Review](experiments/mac16-metal-routed/review.json) ·
[Command spans and case grades](experiments/mac16-metal-routed/attempts/20261219T063750Z-2a1f4124/cases.json)

The [second diagnostic patch](../../native/evon-ple/thin-routed.patch)
changes command boundaries only on selected full 2,048-token graphs.
The control uses the usual graph partition. On a split graph, active
indexed matrix nodes occupy their own command buffers. The operation
order stays fixed and a structural fusion group stays together. This
measures the group including any mapping, weight unpacking, multiplication,
stores and stalls. It cannot distinguish those costs.

In each block of four full graphs, Agent splits the middle two positions
and Code splits the outer two. This balances mean position while retaining
the real causal history. Different positions still have different content,
attention lengths and expert routing. The perturbation check compares the
aggregate time between the first GPU start and final GPU end for six split
and six original graphs per task, including gaps. The routed fraction uses
only intervals containing exclusively active indexed matrix nodes divided
by the complete split envelope. Partial batches and decode do not enter
either fraction.

| Task | Original envelope s | Split envelope s | Change | Routed s | Routed fraction |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agent | 19.617 | 21.592 | +10.07% | 5.646 | 26.15% |
| Code | 21.029 | 20.932 | -0.46% | 5.544 | 26.49% |

**Reject the proposed prioritization.** Both tasks passed all three turns
under a measured 10.51 GiB peak. Both routed fractions fell below 50%.
The Agent grouping also missed the absolute 5% check. Its first full
graph took 2.345 s, unusually short relative to later graphs. Keep that
observation and the original decision. Timing variation, changes in command
granularity and position effects have not been separated. The reported
fractions describe only these traced samples. The remaining time cannot
be assigned to attention, dense layers, memory or another single cause.

For the next AX-03 study, compare identical graph positions in opposite
orders with a separate count for dense, attention and recurrent operations.
Keep the first full batch and report its timing separately. The adjacent
AX-01 priority is still tool accuracy on independent positive and negative
cases. These long tasks exercise a single tool each and cannot change the
BFCL or abstention result.

Rebuild the private module with `python scripts/build_thin_metal.py routed`.
Recheck the existing data without a GPU or model weights with the command below.

```sh
python scripts/check_mac16_routed.py \
  docs/performance/experiments/mac16-metal-routed/attempts/20261219T063750Z-2a1f4124
```

### AX-01 · Binding a tool proposal to one complete record · 2026-12-19

The [frozen trial](experiments/mac16-typed-arguments/plan.json) used eight
new read-only operations. Each question referred to one of two similar
records. An English and a Chinese pair changed only the requested fact,
such as departure versus arrival berth. Every request got one first reply
per arm. The [96 replies](experiments/mac16-typed-arguments/attempts/20261219T064952Z-0d0d9c7a/cases.json)
include the original messages, request fingerprints and private grammar
digests. No operation ran.

| First response | Exact positives | False refusals | Unwanted on negatives | Valid abstentions | Median HTTP |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guided native tool call | 16/16 | 0 | 14/16 | 2/16 | 1.791 s |
| Typed JSON proposal | 14/16 | 2 | 1/16 | 15/16 | 0.941 s |
| Whole-record JSON proposal | 14/16 | 2 | 1/16 | 15/16 | 0.645 s |

Both private grammars permitted an explicit skip. One required the declared
argument types. The other also required all fields to come from one intact
input record. Both rows were always eligible, independent of the label.
Their output strings were identical on all 32 pairs. Both rejected a valid
temperature minimum and a ticket assignee lookup. Both proposed a departure
lookup for an arrival question. There were zero blocks, retries, invalid
responses, transport errors or truncations.

[Reject automatic use](experiments/mac16-typed-arguments/review.json).
Field binding added no correct decisions. The native arm also used a
different prompt and interface. Even with identical proposal text, order
matters. The bound arm was faster in 22 of 22 pairs when it followed typed
and only 5 of 10 when it ran first. These medians cannot establish a speedup.

This isolated source run simulated the 16 GiB profile on a 96 GiB M2 Max.
Peak accounted memory was 10.77 GiB under the 12 GiB guard. The prompts
were short. The 184/200 BFCL diagnostic and 32K task results are unchanged.
The next AX-09 check targets concurrent reservations under memory pressure.
Replay this comparison offline without weights using the following command.

```sh
python scripts/screen_typed_arguments.py --check \
  docs/performance/experiments/mac16-typed-arguments/attempts/20261219T064952Z-0d0d9c7a
```

### AX-09 · Admission at the handoff between two requests · 2026-12-19

The [regression suite](../../tests/test_paged_admission.py) compares the
guard at `3de1111` with a fresh check after acquiring the execution permit.
Keep the real serial gate and paged provider. Simulate process observations,
a 16 GiB Mac, a 12 GiB limit, 9 GiB of first-shard weights and the 64 MiB
PLE allocation. Stop the timer to isolate decisions between its samples.
Test a fresh or exited worker, equality and one byte over, resident and
Metal growth, a queued tool result, missing measurements, and critical
pressure arriving during launch. Require every unsafe request to fail
before prompt processing, every feasible boundary to pass and the next
safe request to recover. No model load, hardware measurement or speed claim.

**Result.** Six of the seven frozen tests failed on the unmodified source
at `3b31207`. The existing critical-pressure check at queue handoff passed.
Cold starts ignored host RSS and PLE capacity. An exited process still
looked warm. A live reader could grow past the budget between watchdog
ticks, and the waiting request proceeded. Startup could also cross into
critical pressure before tokenization. A missing process sample permitted
work without evidence of headroom.

Keep the admission fix. All seven checks and two additional diagnostic
checks pass. The paged provider reserves the first shard, optional draft
and PLE capacity at a cold start. It measures host and worker residency at
handoff and checks again when a newly launched worker becomes ready. The
live charge is the larger of combined RSS and the host footprint plus the
larger of worker footprint and Metal allocation. Measured peaks exclude
prospective startup bytes. Inspect `memory_guard.last_budget_check` for
the phase, measured bytes and startup reservation. Missing macOS readings
return HTTP 503 with `memory_unavailable`. A new admission may succeed
when readings recover. The independent watchdog still blocks a worker
that it observes over budget.

The first broader run stopped at 21 historical replay setup errors because
the GGUF wrapper changed. The replay now pins both the measured wrapper
and the current admission revision. It rejects substitution in either
direction. Six IQ2 spacing tests also exposed a dependency on a worker
counter in the initial fix. Comparing worker identity instead preserved
the existing prompt fixtures. The final targeted run passed 284 tests
and seven subtests. The historical 32K, cold, restore and replay checks
passed without new model runs. Use `uv run --locked pytest -q
tests/test_paged_admission.py` after building the native admission library
to repeat the nine guard checks.

**Remaining risk.** A serial permit prevents simultaneous execution in one
backend. The check cannot predict every future KV, recurrent checkpoint,
staging or Metal scratch allocation. It provides no physical 16 GB or
signed-build qualification. Next, AX-02 and AX-09 should replay a session
with a retained prefix, a fork, a changed dependency and a forced eviction.
Compare each result with clean replay and measure the memory needed to
restore a checkpoint before admitting that restore.

### AX-02 and AX-09 · Replaying a fork after scope changes · 2026-12-19

[Reject promotion](experiments/mac16-session-handoff/review.json). The
[preregistered session](experiments/mac16-session-handoff/plan.json) passed
six of six Agent tasks and only one of six Code tasks. The
[per-call ledger](experiments/mac16-session-handoff/attempts/20261219T074845Z-21691f97/cases.json)
uses one IQ1_S Metal source worker on a 96 GiB M2 Max simulating the 16 GiB
profile, a 12 GiB engine guard and the experimental four-checkpoint 32K
reader. Only synthetic fixtures were used. No client or signed build changed.

For each workload the first 192 synthetic modules formed a reusable
reference. A fork changed the actual ticket or edit operand near module
462. An unrelated change to the first reference module displaced the live
scope. Returning to the original fork then exercised disk restore. Finally
the test trimmed the isolated store and cleared the reuse hint to force
a zero-hit control with the exact same fork input. This kept the process
and OS caches warm. No model restart occurred.

| Stage | Agent cached / 27,709 | Agent first + follow-ups (s) | Code cached / 27,767 | Code first + follow-ups (s) |
| --- | ---: | ---: | ---: | ---: |
| Initial task | 0 | 50.42 + 0.98 | 0 | 53.61 + failed action |
| Unchanged | 27,197 | 1.52 + 0.99 | 27,255 | 2.46 + failed action |
| Changed target | 10,661 | 33.91 + 0.94 | 10,684 | 33.57 + failed action |
| Changed reference | 0 | 54.50 + 0.89 | 0 | 52.82 + 1.01 |
| Restore fork | 10,661 | 35.33 + 0.95 | 10,684 | 33.71 + failed action |
| Evicted fork | 0 | 54.01 + 1.01 | 0 | 52.56 + failed action |

For Agent, repeat and fork delivered 132 output tokens in 37.369 API
seconds (**3.53 tok/s**). Including initial prefill gave 200 in 88.770 s
(**2.25 tok/s**). All six jobs delivered 392 in 235.464 s (**1.66 tok/s**).
Both 30 tok/s targets remain open. Each successful job required the
exact call, tool receipt and follow-up. The five failed Code calls copied
four leading spaces into both arguments despite an explicit request for
no indentation. The same defect appeared after clean eviction. Only the
changed-reference task passed. One observation cannot explain why. No
failed edit was applied, trimmed or retried. Code has no qualifying rate.

The restore lookups included integrity checks and the private slot load.
Agent read 339,635,748 bytes in 0.204 s and Code read 340,225,744 bytes
in 0.203 s. Remaining first-call prefill took 34.49 and 32.18 seconds.
Peak combined accounting reached 10.55 GiB. During lookup, the largest
sample exceeded the starting observation by just 64 KiB and 32 KiB,
respectively. Sampling at the endpoints and every 5 ms can miss allocations.
Retain the existing guard and avoid deriving a reservation from these deltas.

The next AX-01/05 test should constrain string generation only when the
contract requires it, with independent verbatim and abstention controls.
For AX-02, measure the common token count and available checkpoint positions
before changing placement. Include restart and revocation in a separate
trial. Run `uv run --locked pytest -q tests/test_mac16_session.py` to
verify fixture isolation, strict rejection and the recorded failure pattern.

### AX-01 and AX-05 · Constraining line arguments during decoding · 2026-12-19

[Reject promotion](experiments/mac16-line-shapes/review.json). The
[paired study](experiments/mac16-line-shapes/plan.json) tested a private
Qwen XML parser overlay on the 96 GiB M2 Max with simulated 16 GiB profile
selection and a real 12 GiB limit. Both IQ1_S workers received the same
JSON Schema patterns. The control observed the declarations. The candidate
also translated those two patterns into grammar rules during sampling.
Neither supplied a filename, comparison operator or numeric answer. Tool
choice remained automatic. Edits were applied only to synthetic strings
after exact grading, with no trimming, repair or retry.

The [first attempt](experiments/mac16-line-contract/review.json) stopped
because replacing a read-only system instruction also removed 192 reference
modules. The stream finished, but its 17,303 input tokens failed the 27,500
minimum. Its answer was not graded. The replacement study used new operands
and checked the reference segment before launch. No partial results carried
over.

| Task | Initial input tokens | Observe, total API s | Bind, total API s | Verified in both arms |
| --- | ---: | ---: | ---: | --- |
| Edit without indentation | 27,809 | 53.877 | 56.832 | Exact lines, receipt and recall |
| Inspect without editing | 27,773 | 54.391 | 51.409 | 5672, no tool |
| Preserve four spaces | 27,818 | 56.966 | 52.664 | Exact lines, receipt and recall |
| Report without editing | 27,777 | 52.926 | 50.999 | 8326, no tool |
| Agent lookup | 27,709 | 54.230 | 52.594 | Exact ticket, receipt and recall |

The [case ledger](experiments/mac16-line-shapes/attempts/20261219T082327Z-1e100acc/cases.json)
shows **5/5 in each arm**, including 3/3 exact actions, 0/2 unwanted
API-visible attempts, zero application blocks, zero missing actions and
zero truncations. Native instrumentation recorded two field matches on
each of 16 Code parser builds per arm and none for Agent. This records
grammar selection. It cannot tell how many tokens the sampler suppressed.
Peak guard accounting was 10.54 GiB in both arms.

All initial requests had zero reused tokens. Including cold prefill and
both follow-ups, the Agent task delivered 64 output tokens at 1.18 and
1.22 tok/s, respectively. The two edits together delivered 208 at 1.88
and 1.90 tok/s. These are single observations in fixed order. There was
no continuous-work trial, general tool benchmark or signed installer test.
The accuracy tie fails the required improvement. Both arms saw the same
patterns and different operands from the prior session, so the effect of
declaring patterns alone remains unknown. The default reader is unchanged.

Regrade the stored API responses offline.

    uv run --locked python scripts/check_mac16_lines.py docs/performance/experiments/mac16-line-shapes/attempts/20261219T082327Z-1e100acc

For AX-02, instrument the exact token prefix, available checkpoint positions
and selected reuse before changing placement. The current four-state reader
can still skip ordinary mid-prompt checkpoints. For AX-01, move to independent
multi-tool tasks that can distinguish tool selection from argument shape.

### AX-02 and AX-11 · Where a late edit loses its prefix · 2026-12-19

The [native trace study](experiments/mac16-checkpoint-trace/plan.json)
recorded token counts and recurrent state positions before invalidation.
It did not change placement. The [ledger](experiments/mac16-checkpoint-trace/attempts/20261219T084822Z-6279d3f7/cases.json)
and [review](experiments/mac16-checkpoint-trace/review.json) cover a
96 GiB M2 Max simulating 16 GiB, IQ1_S, one slot and a 12 GiB engine
guard. Peak accounting reached 10.56 GiB. Both workloads passed all five
exact actions, receipts and recall turns. The Code tool declared the
unindented line pattern with no private grammar binding.

| Live fork | Common tokens | Available states before invalidation | Selected | Common tokens recomputed |
| --- | ---: | --- | ---: | ---: |
| Agent | 25,733 | 10,661 / 27,197 / 27,741 / 27,798 | 10,661 | 15,072 |
| Code | 25,813 | 10,726 / 27,297 / 27,876 / 27,933 | 10,726 | 15,087 |

On both live forks, three of four states fell after the first changed token.
The unchanged repeat used the state 512 tokens before prompt end. These
counts isolate a placement gap inside a long user message. The reader
could not use a later recurrent state without also consuming changed input.

| Stage | Agent first + follow-ups (s) | Code first + follow-ups (s) |
| --- | ---: | ---: |
| Seed | 50.685 + 1.004 | 54.130 + 0.966 |
| Repeat | 1.636 + 1.386 | 2.360 + 1.074 |
| Fork | 33.558 + 1.223 | 33.900 + 1.217 |
| Restart | 34.889 + 1.287 | 35.410 + 1.031 |
| New application key | 54.420 + 0.908 | 52.948 + 0.987 |

Repeat plus fork delivered 132 Agent tokens in 37.802 s (3.49 tok/s)
and 206 Code tokens in 38.551 s (5.34 tok/s). Including the seed gave
200 in 89.490 s (2.23 tok/s) and 309 in 93.647 s (3.30 tok/s).
The 30 tok/s targets remain open. Only API request time counts here.

Each private worker unload was followed by a new worker generation.
The service remained up. Disk restored just the pre-user state, matching
the seed writes of 339,635,748 and 341,303,128 bytes. Both revoked keys
received HTTP 401 without a native trace entry. Identical requests with
fresh keys had zero initial reuse and no disk read. These observations
test access isolation, not physical deletion. No production service,
installed client or default profile changed.

Next test one existing batch boundary near three quarters of the long
user message while holding the state count at four. Keep the disk boundary
unchanged. Regrade offline with the following command.

    uv run --locked python scripts/check_mac16_checkpoints.py docs/performance/experiments/mac16-checkpoint-trace/attempts/20261219T084822Z-6279d3f7

### AX-02 and AX-11 · One interior checkpoint within four states · 2026-12-19

[Retain for a broader trial](experiments/mac16-interior-checkpoint/review.json).
The [private source candidate](experiments/mac16-interior-checkpoint/plan.json)
saved one recurrent state at the existing batch start at or immediately
before three quarters of a long final user message. When four states were
full and the latest snapshot advanced by at most one checkpoint step, it
replaced the recent tail while protecting the first user boundary. The
placement rule received no edit offset. Normal exact token comparison,
invalidation and the pre-user-only disk policy remained in effect.

The [control](experiments/mac16-checkpoint-trace/attempts/20261219T084822Z-6279d3f7/cases.json)
and [candidate](experiments/mac16-interior-checkpoint/attempts/20261219T085729Z-bacfdb14/cases.json)
used identical first requests and weights. Both passed **10/10** three-turn
jobs. Only the server implementation library changed among the original
measured inputs. This was one sequential source pair on the 96 GiB M2 Max
simulating 16 GiB. The 12 GiB guard recorded peaks of 10.56 and 10.55 GiB.

| Late edit | Reused tokens, control → candidate | Recomputed common tokens | First prefill (s) | Three API requests (s) |
| --- | ---: | ---: | ---: | ---: |
| Agent | 10,661 → 22,949 | 15,072 → 2,784 | 32.955 → 9.019 | 34.780 → 10.533 |
| Code | 10,726 → 23,526 | 15,087 → 2,287 | 32.599 → 8.452 | 35.116 → 11.068 |

| Candidate stage | Agent first + follow-ups (s) | Code first + follow-ups (s) |
| --- | ---: | ---: |
| Seed | 49.475 + 1.094 | 53.791 + 0.963 |
| Repeat | 1.726 + 1.217 | 2.303 + 1.048 |
| Fork | 9.639 + 0.894 | 9.941 + 1.127 |
| Restart | 33.092 + 1.168 | 34.745 + 1.071 |
| New application key | 52.694 + 1.067 | 53.179 + 1.187 |

| Output tokens / summed API seconds | Control tok/s | Candidate numerator / seconds | Candidate tok/s |
| --- | ---: | ---: | ---: |
| Agent repeat + fork | 3.49 | 132 / 13.475 | 9.80 |
| Agent including seed | 2.23 | 200 / 64.043 | 3.12 |
| Code repeat + fork | 5.34 | 206 / 14.419 | 14.29 |
| Code including seed | 3.30 | 309 / 69.174 | 4.47 |

No segment reached 30 tok/s. Unchanged repeats retained exactly the same
hit counts. Repeat prefill rose from 0.925 to 0.986 s for Agent and from
0.923 to 0.982 s for Code. The new-key Code job rose from 53.935 to
54.366 s. The two private restarts restored only the original pre-user
lengths and byte counts. Both revoked keys received HTTP 401 before native
admission, and both replacements began with zero hits.

A single late edit location favors an interior state. Test unseen early,
middle and late edits, varying tool sizes, sustained memory pressure and
both run orders before enabling any default. The study does not qualify
a physical 16 GiB Mac, an installer or broad tool accuracy. Regrade offline.

    uv run --locked python scripts/check_mac16_interior.py docs/performance/experiments/mac16-interior-checkpoint/attempts/20261219T085729Z-bacfdb14

### AX-02 and AX-09 · Early, middle and late repository edits · 2026-12-19

[Reject promotion](experiments/mac16-edit-sweep/review.json). The
[preregistered crossover](experiments/mac16-edit-sweep/plan.json) reused the
two frozen server libraries and changed the inputs. Block 0 ran control
then interior, with Agent before Code. Block 1 reversed both orders.
Each arm started a fresh private service. Both used IQ1_S on the 96 GiB
M2 Max with simulated 16 GiB selection, a real 12 GiB guard and four states.
In each sequence the target changed on every edit. Earlier dependency
changes accumulated. Repeat and middle also returned 36 validation lines
alongside the tool result. All turns stayed in the 32K protocol band.

**Each reader produced 20/20 correct initial operations but only 12/20
complete jobs.** The same eight jobs failed in each arm. Agent failed on
the repeat and middle edit, Code on the early and late edits in both
blocks. All sixteen failures wrapped the receipt in a Markdown code block.
The grader required a bare JSON object and stopped before recall. No
answers were rewritten or retried. There were zero missing positive
actions, application interventions or truncations. This positive-only
workload cannot estimate unwanted calls or qualify the 200-case gate.

The [raw ledger](experiments/mac16-edit-sweep/attempts/20261219T091637Z-94d10a64/cases.json)
retains every response, native checkpoint list and per-request timing.
Each cell below gives **control → interior** wall seconds across all API
requests actually made. An asterisk denotes time to a failed receipt in
both arms. No failed task earns throughput credit.

| Block and workload | Seed | Repeat | Early | Middle | Late |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 Agent | 51.51 → 52.01 | 3.00 → 3.24* | 35.10 → 33.63 | 36.17 → 35.18* | 35.75 → 11.74 |
| 0 Code | 56.45 → 54.81 | 4.41 → 3.83 | 36.76 → 35.53* | 37.34 → 37.22 | 36.22 → 12.37* |
| 1 Code | 53.97 → 53.81 | 4.27 → 4.35 | 35.97 → 35.57* | 38.36 → 37.05 | 37.60 → 12.23* |
| 1 Agent | 53.88 → 53.27 | 3.14 → 3.70* | 34.29 → 33.57 | 34.28 → 34.99* | 34.22 → 11.57 |

| Late edit | Control first + follow-ups (s) | Interior first + follow-ups (s) | Extra tokens reused |
| --- | ---: | ---: | ---: |
| 0 Agent | 34.74 + 1.01 | 10.52 + 1.22 | 12,288 |
| 0 Code, failed | 35.51 + 0.71 | 11.59 + 0.78 | 12,800 |
| 1 Code, failed | 36.89 + 0.71 | 11.30 + 0.93 | 12,800 |
| 1 Agent | 33.20 + 1.02 | 10.23 + 1.34 | 12,288 |

The first changed record was at module 232, 342 or just before 479 in
block 0 and 251, 370 or just before 448 in block 1. Earlier changes
invalidated the interior state. The two policies reused identical token
counts outside the late edits. Peak accounting stayed below 10.56 GiB
by both the guard and independent samples at 10 ms intervals plus job
boundaries. Sampling may miss shorter peaks. Each seed wrote one private
snapshot. No other stage read or wrote a snapshot.

Every continuous segment and every seed-inclusive segment contained a
failure. Neither 30 tok/s target has a qualifying rate. Keep this policy
out of the default reader. Next isolate the receipt format using a
declared JSON contract on that turn only, with fresh fixtures and exact
grading. Verify that tool definitions stay in the rendered prefix and
that a disabled tool cannot fire. Regrade the current evidence offline.

    uv run --locked python scripts/check_mac16_edit_sweep.py docs/performance/experiments/mac16-edit-sweep/attempts/20261219T091637Z-94d10a64

### AX-05 and AX-01 · Strict receipts after automatic selection

**Keep the explicit option and expand coverage.** The [frozen study](experiments/mac16-receipts/plan.json)
compared free text with the [strict output contract](../api.md#strict-structured-answers)
on the same IQ1_S reader. Both arms exposed the same tool for the first
action and the recall question. Only the tool-result turn in the candidate
declared two required strings and disabled dispatch. The schema supplied
neither the answer nor the allowed status values. The grader required an
exact operation, the actual in-memory result and unquoted recall.

The [case ledger](experiments/mac16-receipts/attempts/20261219T094950Z-27fc33ad/cases.json)
has two distinct positive tasks, each repeated with 36 additional validation
lines, and two separate read-only tasks per arm. Both arms got **4/4 first
actions** and **2/2 abstentions** correct. There were zero raw unwanted
calls, interceptions, missing calls, false blocks, retries or truncations.
The control completed **3/4** jobs. Markdown fences invalidated its second
Agent receipt. The strict arm completed **4/4** with no stripping, editing
or retries. Receipt reuse was unchanged across the arms.

| 32K job | Control first + follow-ups (s) | Strict first + follow-ups (s) | Cached receipt tokens |
| --- | ---: | ---: | ---: |
| Agent seed | 50.63 + 0.97 | 54.29 + 0.97 | 27,741 |
| Agent repeat | 1.85 + 1.76 to failure | 1.58 + 1.80 | 27,741 |
| Code seed | 57.11 + 1.26 | 59.07 + 0.96 | 27,876 |
| Code repeat | 3.01 + 1.73 | 2.73 + 2.08 | 27,876 |

The failed control rules out a paired Agent rate. The Code repeat measured
21.74 versus 21.40 output tok/s. Including the Code seed gives 3.26 versus
3.18 output tok/s. These are single-order observations. UI tests overlapped
part of the strict run. Neither 30 tok/s goal nor the 200-case first-call
gate is qualified. The source experiment on a 96 GiB M2 Max simulated 16 GiB
with a 12 GiB engine guard. Peak guard and sampled accounting reached
10.55 GiB in the control and 10.57 GiB in the candidate. Short spikes may
escape sampling. Physical 16 GiB, Metal validation-only decoding and the
installer require separate qualification. See the [decision](experiments/mac16-receipts/review.json).

Regrade without starting a worker.

    uv run --locked python scripts/check_mac16_receipts.py docs/performance/experiments/mac16-receipts/attempts/20261219T094950Z-27fc33ad

### AX-03 · Matched operation families at 32K

**Reject single-family prioritization.** The [prospective plan](experiments/mac16-metal-families/plan.json)
paired identical graph positions across two private processes. The first split
six full graphs per task at fusion boundaries. The second inverted the schedule.
Each task supplied 12 matched pairs of 2,048-token graphs. Shorter batches,
decode and follow-ups are outside the family shares. Both processes passed the
original action, receipt and recall on both tasks. The
[sealed cases](experiments/mac16-metal-families/attempts/20261219T100435Z-e7fdbedb/cases.json)
preserve the completion records, including every overlapping range.

| Workload | Ordinary → split GPU envelope | Split first | Ordinary first | Pooled |
| --- | ---: | ---: | ---: | ---: |
| Agent | 41.445 → 41.892 s | −6.35% | +9.90% | +1.08% |
| Code | 43.591 → 44.400 s | +0.24% | +3.49% | +1.86% |

Pooling hid opposite order effects outside the 5% tolerance on Agent.
The split changed 21 command buffers to 1,063 per graph. Concurrent intervals
occupied 0.543 ms on Agent and 0.520 ms on Code across the matched full
graphs. Any overlap fails the original decision rule. For diagnosis only,
an interval sweep sets simultaneous time aside and credits each other
interval to at most one family. The groups can include auxiliary work.

| Split envelope | Dense | Routed | Flash attention | Recurrent | Other, mixed, gaps and overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agent | 36.98% | 25.92% | 20.84% | 6.29% | 9.97% |
| Code | 37.25% | 26.05% | 20.65% | 6.31% | 9.73% |

No family reached 40%. Optimizing routed projections alone would leave
most of the observed work intact. Next measure fewer boundaries within
unchanged schedules and separate dense projection shapes from auxiliary
work. Keep the observer out of the production reader.

| Job | Cold prefill (s) | Three API calls (s) | Generated tokens | Output tok/s including prefill |
| --- | ---: | ---: | ---: | ---: |
| Agent, original schedule | 45.93 | 47.56 | 64 | 1.35 |
| Agent, inverted | 49.31 | 51.39 | 64 | 1.25 |
| Code, original schedule | 50.37 | 52.89 | 105 | 1.99 |
| Code, inverted | 50.81 | 53.52 | 105 | 1.96 |

This IQ1_S source probe ran on a 96 GiB M2 Max simulating 16 GiB.
The 12 GiB guard reported a 10.52 GiB peak. Cold means zero reused prompt
tokens. The OS file cache was uncontrolled. These instrumented timings
do not qualify either 30 tok/s target, a physical 16 GB machine, a
signed build or the independent tool selection gate. Regrade offline with

    uv run --locked python scripts/check_mac16_families.py docs/performance/experiments/mac16-metal-families/attempts/20261219T100435Z-e7fdbedb

### AX-01 and AX-05 · Two tools and nested receipts at 32K

**Reject promotion.** In the [paired study](experiments/mac16-nested/plan.json),
the model had to choose between reading a CI ticket and editing one line.
Each workload changed the target value and reversed the tool order on
its second job. The tool returned both a current and an obsolete snapshot.
The second job also included 24 log lines. We graded the status, receipt,
version, boolean and ordered list against the local operation. The schema
contained no expected values. The [original responses and checkpoint traces](experiments/mac16-nested/attempts/20261219T103229Z-14ced134/cases.json)
include failed jobs and preserve whitespace.

| Per arm | Validate after generation | Native strict schema |
| --- | ---: | ---: |
| Exact first tool and arguments | 2/4 | 2/4 |
| Exact nested receipts among jobs reaching that step | 0/2 | 2/2 |
| Correct recall among jobs reaching recall | 0 attempts | 2/2 |
| Completed Agent jobs | 0/2 | 2/2 |
| Completed Code jobs | 0/2 | 0/2 |
| Exact independent read-only answers without calls | 2/2 | 2/2 |
| Peak observed across guard and samples | 10.49 GiB | 10.57 GiB |

Both Code requests explicitly named `replace_line`. In each arm the
model proposed `read_ci_run` twice, first with the release name and
then with an unrelated ticket. Both proposals failed before a tool
result existed. There is no Code receipt score. Each arm had zero raw
calls on negatives, missing positive actions, policy interceptions,
false blocks, retries or truncations. The fixture stopped on a wrong
operation and never executed a real effect. Neither successful Agent
receipt used a stale value. Both control receipts contained Markdown
fences and failed without repair.

| Positive job | Control action / receipt / recall (s) | Strict action / receipt / recall (s) |
| --- | ---: | ---: |
| Agent seed | 52.29 / 55.68 failed / — | 52.43 / 1.24 / 0.40 |
| Agent edit | 55.80 / 56.13 failed / — | 52.28 / 1.79 / 0.38 |
| Code seed | 53.55 failed / — / — | 52.86 failed / — / — |
| Code edit | 52.90 failed / — / — | 52.47 failed / — / — |

**Why the receipt latency diverged.** Both public receipt requests
disabled dispatch and carried both definitions. Replaying request
preparation with the recorded Agent actions showed that the GGUF
adapter omitted both definitions in the plain control and retained
both for strict output. Only 11 tokens matched the previous prompt
in the control and no checkpoint could be reused. The strict reader
reused 27,888 tokens for each receipt and 28,057 and 28,317 for recall.
Tool reordering also left the edited strict action with only 63 common
tokens and no checkpoint. The clocks include the cost of rebuilding
the prefix. This comparison cannot isolate grammar overhead. No paired
segment qualified for a throughput comparison.

The IQ1_S source reader ran in two private processes on a 96 GiB M2 Max
simulating 16 GiB with a 12 GiB guard. The validation-only arm used the
same GGUF model. The Metal validator was tested separately offline,
without generating on Metal. The sample covers four distinct positive
jobs and two negatives shared across arms. It does not qualify the
200-case gate, either 30 tok/s target, physical 16 GB hardware or a
signed build. Next isolate operation selection from argument generation
with new read, edit and abstain tasks. Hold tool order and the rendered
definitions constant when comparing receipt decoders. Regrade offline with

    uv run --locked python scripts/check_mac16_nested.py docs/performance/experiments/mac16-nested/attempts/20261219T103229Z-14ced134

### AX-01/02/05 · Stable tool definitions and strict receipts · 2026-12-19

The [frozen plan](experiments/mac16-catalog/plan.json) at `1efaa96` used
fresh operands, stable operation order, an explicit seed request, a
paraphrased edit and independent prohibitions. Both arms kept the definitions
on scoped tool returns with dispatch disabled. The control received plain
text graded offline. The candidate requested native schema decoding only
for receipts. Both used the same IQ1_S GGUF reader in separate processes
on a 96 GiB M2 Max simulating 16 GiB. The maximum sampled or guarded usage
was 10.57 GiB under a 12 GiB ceiling. Each request reserved 4,096 tokens
inside the 32,768-token window.

| Job | Plain action / receipt / recall (s) | Strict action / receipt / recall (s) |
| --- | ---: | ---: |
| Agent seed | 51.52 / 1.67 failed / — | 53.12 / 1.38 / 0.38 |
| Agent cumulative edit | 34.87 / 2.18 / 0.66 | 32.90 / 2.20 / 0.45 |
| Code seed | 55.99 failed / — / — | 54.85 failed / — / — |
| Code cumulative edit | 34.36 failed / — / — | 33.60 failed / — / — |

The [case ledger](experiments/mac16-catalog/attempts/20261219T110305Z-ce0c9acd/cases.json)
shows equal receipt reuse of 27,888 and 27,890 tokens in each arm.
Edited actions restored a 10,830-token checkpoint in both workloads.
Two earlier dependencies changed before the target, so this measures a
cumulative edit. The first action still consumed 32.90 of 35.55 seconds
on the passing strict Agent edit. Both arms generated 115 tokens across
that job, yielding 3.05 tok/s plain and 3.23 tok/s strict. One edit
cannot establish a repeatable effect or isolate grammar cost. No paired
cold-inclusive or Code segment qualified.

Each arm selected and populated the correct operation on 2/4 jobs.
Strict Agent receipts passed both structure and value checks with correct
recall on 2/2. Plain passed 1/2. Markdown fences invalidated the other
answer. Both Code requests proposed `read_ci_run` with `amber-pine` as a
ticket instead of editing a line. The grader stopped there. No Code receipt
was generated. A separate [native template replay](experiments/mac16-catalog/code-templates.json)
found both tool descriptions and the full user message at the recorded
lengths, including the named edit. Order bias remains untested. Each arm
passed 2/2 negative cases with zero raw calls, blocks, false refusals,
missing actions, unwanted follow-ups, retries or truncations.

[Decision](experiments/mac16-catalog/review.json) — keep the scoped plain
catalog out of defaults because paired Code coverage is missing. Strict
output remains supported. Next separate a constrained operation decision
including abstention from argument synthesis. Balance tool order across
fresh sessions and account for both calls. This small source study cannot
qualify the 200-case floor, either 30 tok/s target, physical 16 GB Macs
or signed installers.

Regrade the sealed attempt offline. The optional second command needs the
matching local reader and shards. It only renders and tokenizes prompts.

    attempt=docs/performance/experiments/mac16-catalog/attempts/20261219T110305Z-ce0c9acd
    uv run --locked python scripts/check_mac16_catalog.py "$attempt"
    uv run --locked python scripts/inspect_mac16_catalog.py "$attempt"

### AX-01/05 · Separating operation selection from argument generation · 2026-12-19

**Advance to a broader quality screen.** Both Code jobs failed with direct
automatic dispatch. Both succeeded when the model first chose the operation
and then populated typed fields. The [plan](experiments/mac16-split/plan.json)
at `e4d00fe` used fresh operands and positions. Both arms saw each tool
first once per positive workload. Named requests put the read tool first
and paraphrases put the edit first, so order and wording remain confounded.

The [driver](../../scripts/measure_mac16_split.py) asked for one of the two
operation names or `none`. For a correct choice, a second request generated
argument strings. The schema contained field names and types only. The
unchanged grader required the authoritative ID or exact path, old line,
new line and resulting diff. A wrong operation ended that job. The driver
constructed only a local call envelope from the selected name and raw
argument text. No external operation ran. Both arms required the same
strict nested receipt and exact recall. A negative needed the exact
read-only answer as well as abstention. The split arm generated its answer
in a string field. The inherited ledger flag `strict` identifies this arm.

| Stage | Direct auto | Split |
| --- | ---: | ---: |
| Correct operation | 2/4 | 4/4 |
| Exact first action including arguments | 2/4 | 4/4 |
| Exact nested receipts reached | 2/2 | 4/4 |
| Exact recall reached | 2/2 | 4/4 |
| Complete positive jobs | 2/4 | 4/4 |
| Correct independent negatives | 2/2 | 2/2 |
| Peak guard or combined sample | 10.57 GiB | 10.52 GiB |

In the [raw ledger](experiments/mac16-split/attempts/20261219T113231Z-3d20c1c3/cases.json),
the direct Code proposals both requested `read_ci_run` with `CI-6496`.
The input ends with the path for rule 0496, but contains no such ticket.
The split arm changed only the comparison operator for limits 6859 and
3917, then returned and recalled the fresh receipt. Each arm recorded
zero prohibited selections, raw negative calls, negative interceptions,
false policy blocks, false abstentions, disabled dispatches, invalid
receipts, stale values, retries or truncations. No policy router intervened.

| Cold job | Direct first + follow-ups (s) | Split selection + arguments (s) | Split receipt + recall (s) |
| --- | ---: | ---: | ---: |
| Agent named | 51.50 + 2.21 | 51.41 + 1.37 | 2.32 + 0.48 |
| Agent paraphrase | 55.66 + 2.76 | 52.27 + 1.06 | 3.15 + 0.40 |
| Code named | 55.21 failed | 52.84 + 1.58 | 2.27 + 0.40 |
| Code paraphrase | 59.11 failed | 52.39 + 1.71 | 3.65 + 0.40 |

Every job started under a new cache key with zero reuse. Each API call
reserved 4,096 tokens after 27,500–28,672 measured input tokens in a
32,768-token window. The Agent pair took 112.12 s direct and 112.47 s
split. The output counts were 230 and 172 tokens respectively, yielding
**2.05 and 1.53 output tok/s** including cold prefill. Lower output volume
accounts for most of the rate difference. These clocks sum API calls
through stream termination. Neither Code comparison nor continuous
throughput qualifies. The split runner reused 27,380–27,416 tokens on
positive argument and receipt turns. It still reprocessed 470 eligible
tokens before arguments and 469 before receipts on each job. Test a
checkpoint at the immutable task boundary separately.

The [review](experiments/mac16-split/review.json) applies to two private
IQ1_S source processes run sequentially on a 96 GiB M2 Max simulating
16 GiB under a 12 GiB guard. The diagnostic uses multiple model requests
for one proposed action. It does not qualify the production API, a physical
16 GB Mac, a signed release or the 93% target. An [offline input inventory](experiments/mac16-split/catalogs.json)
validated 200 BFCL selection schemas without inference. Of 200 catalogs,
170 include optional arguments, 68 include defaults and 74 include
containers. These sets overlap. Preserve omission and distinguish it from
an explicit null or default before scaling this design beyond two tools.

Regrade offline. The second command requires the pinned BFCL question file.

    uv run --locked python scripts/check_mac16_split.py docs/performance/experiments/mac16-split/attempts/20261219T113231Z-3d20c1c3
    uv run --locked python scripts/inspect_split_catalogs.py

### AX-01 and AX-05 · Compiled field guidance · 2026-12-19

The [plan](experiments/mac16-compiled-fields/plan.json) varied first-turn
instructions for quoted literals and mathematical string parameters on
the same expert IQ1 pack. All 200 original requests had a single attempt.
The [paired regrade](experiments/mac16-compiled-fields/audit.json) found
one recovery and no regressions against 184/200. Preserving an artist's
name helped. Both power expressions still used the original caret syntax.
At **185/200 (92.5%)** the candidate misses the 186-call floor.

Of 30 independent irrelevance cases, 21 answered without a call, five
proposed unwanted calls and four stopped incomplete. Five responses hit
the token cap, including one unwanted proposal. No tool was executed or
filtered. The [ledger](experiments/mac16-compiled-fields/attempts/20261219T123405Z-9c0afe1f/cases.json)
retains each negative reply and every positive call. Peak guarded usage
was 10.88 GiB on a 96 GiB M2 Max simulating 16 GiB. Both three-turn jobs
passed with zero initial reuse. They carried explicit instructions and
bypassed this policy. See the [rejection](experiments/mac16-compiled-fields/review.json).

| 32K job | Input | First prefill | Three API calls | Output | Including cold prefill |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agent | 27,703 | 44.59 s | 46.26 s | 64 | 1.38 tok/s |
| Code | 27,761 | 48.79 s | 51.59 s | 105 | 2.04 tok/s |

[Projection accounting](experiments/mac16-compiled-fields/projection-work.json)
uses only blocks 0 through 38 to avoid counting final-layer rows removed
by output selection. Count eight active experts per token, shared
projections, hyper-connections and attention projections. Exclude
attention scores, state updates, PLE, routing, the last layer and the
output head. At two operations per multiply-add, the selected Agent
projections alone represent 148.81 trillion nominal operations. Even
granting all 2.13 seconds to prefill for a 64-token answer at 30 tok/s
requires 20.9 times the observed prompt rate. These are algorithmic
counts, not device counters or a claim about hardware limits.

With the original pack, pinned BFCL files and the optional gguf Python
package already available locally, replay the checks without inference.

```sh
d=docs/performance/experiments/mac16-compiled-fields
uv run --locked python scripts/check_compiled_fields.py "$d"/attempts/* | diff - "$d/audit.json"
uv run --offline --with gguf python scripts/estimate_qwen4_prefill.py "$d"/attempts/* \
  .build/mixed/expert/evon-00001-of-00002.gguf | diff - "$d/projection-work.json"
```

### AX-01 · Single-action generation, 2026-12-19

The [first-response audit](experiments/mac16-serial-actions/audit.json)
regraded every original proposal with exact argument types. On the same
expert-refit IQ1 pack, explicitly requesting one native action recovered
both extra-call failures with no regressions. Caller-provided
`parallel_tool_calls: false` now reaches the GGUF reader. The automatic
policy and the refit remain research options.

| Diagnostic | Exact BFCL Multiple | Complete negative abstentions | Unwanted proposals | Truncations on negatives |
| --- | ---: | ---: | ---: | ---: |
| [Compiled fields](experiments/mac16-compiled-fields/audit.json) | 185/200 | 21/30 | 5 | 5 |
| [Single action](experiments/mac16-serial-actions/review.json) | 187/200 | 21/30 | 5 | 5 |

One unwanted proposal was truncated. The reader rejected it before
dispatch. This counts in both columns. The **93.5%** positive result
passes the 93% development floor. The independent abstention gate fails.
Nine wrong values, one missing parameter, one wrong operation and two
stops without a call remain. No second attempts or argument edits count.

The physical test host was a 96 GiB M2 Max with a simulated 16 GiB
selector, 12 GiB engine limit and nominal 4 GiB system reserve. Peak
accounting reached 10.89 GiB. Both tasks used one 32,768-token slot with
4,096 reserved and zero initial prefix hits. Agent prefilled 27,703 tokens
in 44.33 s and returned 64 tokens across three requests in 45.98 s
(1.39 output tok/s). Code prefilled 27,761 in 45.11 s and returned 105
in 47.68 s (2.20 output tok/s). The long tasks already provide explicit
instructions. They check for regressions outside the new policy.
Physical 16 GB and signed-build qualification remain open.

With pinned BFCL inputs present, replay the audit. The second command
must fail on the independent abstention gate.

```sh
d=docs/performance/experiments/mac16-serial-actions
uv run --locked python scripts/check_compiled_fields.py "$d"/attempts/* | diff - "$d/audit.json"
make perf-tool-accuracy-lint TOOL_ATTEMPT="$(echo "$d"/attempts/*)"
```

A [separate paired check](experiments/mac16-action-scope/audit.json)
used 15 new single-function requests and 15 new irrelevant requests.
With one native action allowed, the control passed 15 useful calls and
10 abstentions. Stronger wording about the requested object, operation
and direction reduced these to 14 and 8. Both arms proposed the same
three unwanted calls. Negative truncations rose from two to four.
Reject the wording change. Keep these samples separate from BFCL Multiple.

### AX-03 · Dense prefill at the 32K boundary, 2026-12-19

All runs below used the original IQ1_S weights and 2,048-token microbatches. The accurate first-call study used a different weight pack. Each first request had zero prefix hits. The 96 GiB M2 Max used a 12 GiB engine guard. The OS file cache was uncontrolled.

| Order | Agent cold s, base → wide | Code cold s, base → wide | Pooled prefill change | API wall change |
| --- | ---: | ---: | ---: | ---: |
| Wide first | 44.98 → 43.75 | 47.38 → 45.08 | -3.82% | -3.70% |
| Base first | 45.82 → 46.36 | 47.38 → 49.05 | +2.37% | +2.02% |

The first-order gain did not meet the same threshold in reverse. Never pool across a failed order. Keep the module out of the product.

The [crossover audit](experiments/mac16-wide-tiles-reverse/audit.json) checks both orders and every common input digest. Each order needs faster Agent and Code prefill, at least 3% lower pooled prefill and lower total API time. The [earlier transpose diagnostic](experiments/mac16-dense-tiles/review.json) slowed pooled prefill by 6.47% and also had an untracked source at recording time. It cannot qualify a performance claim.

```sh
uv run --locked python scripts/check_wide_crossover.py docs/performance/experiments/mac16-wide-tiles-reverse/attempts/*
```

The [alternating-panel trial](experiments/mac16-alternate-tiles/audit.json)
kept the original 64 by 32 tile and traded 6 KiB of additional threadgroup
memory for one fewer barrier per K step. All 24 synthetic GPU comparisons
were bit identical. Four real tasks passed. Agent prefill fell from
47.35 to 44.48 s, but Code rose from 46.67 to 48.53 s. Combined prefill
fell only 1.08% and total API time fell 1.09%. Reject this variant.
The original Agent controls ranged from 43.25 to 47.35 s across these
experiments. Measure which shapes dispatch and how much GPU time they
consume before tuning another tile. Keep OS file-cache state distinct
from the verified zero prompt-cache hits.

### AX-01 · Separate capability review, 2026-12-19

Both screens alternated the serial control and the candidate on each input.
Each used a fresh 15 positive and 15 negative BFCL cohort. Both stages
shared 160 generation tokens. No tool was executed. A capability review
had no tools attached. Only an explicit, complete CALL decision could
request arguments. ABSTAIN exposed the model's own explanation.

| Paired sample | Exact positive calls | Complete abstentions | Unwanted calls | API seconds for 30 cases |
| --- | ---: | ---: | ---: | ---: |
| [Explanation first](experiments/mac16-relevance/audit.json), serial → candidate | 15 → 11 | 8 → 15 | 2 → 0 | 80.41 → 101.72 |
| [Decision first](experiments/mac16-compact-relevance/audit.json), serial → candidate | 15 → 15 | 7 → 12 | 4 → 2 | 67.73 → 80.09 |

Two first-screen positives lost their argument budget and two were refused.
The compact screen capped review at 64 tokens. One negative review hit
that limit before completing its explanation. It counts as a failure.
The remaining two negative failures, irrelevance_165 and irrelevance_213,
describe functions that appear to serve the request. Keep the original
labels and record the ambiguity for an independent annotation review.
Never use their identifiers to change routing. Neither screen passed.
Compare within rows only. These single-function cases cannot replace the
200-case BFCL Multiple qualification.

Replay the raw messages and budget accounting with pinned BFCL files.

```sh
for policy in relevance compact_relevance; do
  d="docs/performance/experiments/mac16-${policy//_/-}"
  uv run --locked python "scripts/screen_$policy.py" --check "$d"/attempts/* | diff - "$d/audit.json"
done
```

### AX-03 · Dense operand traffic, 2026-12-19

Two isolated Metal studies used seven real quantized matrix slices from
the expert refit and deterministic FP32 input at 2,048 and 1,024 rows.
Each completed 294 command buffers with bitwise parity and intact output
guards. Each also retains a failed compiler warmup. The largest projection
had 2,048 input and 12,288 output channels. At 2,048 rows its median was
10.796 ms with the original kernel and 13.076 ms with the faster of two
[expanded panels](experiments/mac16-panel/review.json). Expansion included
both conversions and needed up to 56 MiB extra device storage.

[Direct SIMD input loads](experiments/mac16-direct/review.json) eliminated
2 KiB of threadgroup storage and slowed that projection by 13.1% at 2,048
rows and 13.0% at 1,024. Removing only the inner scheduling fences did
not meet the 10% threshold either. Retain shared activation staging.
GPU intervals exclude allocation, CPU submission and the rest of the
model. No serving default changed.

### AX-03 · Adjacent query heads, 2026-12-19

The [sparse grid study](experiments/mac16-gqa/audit.json) changed which
query and head each threadgroup owns. It preserved the selected rows and
arithmetic order. The private reader loaded the measured Metal library.
The dispatch marker observed 2,048 queries, a 2,051-position upper bound
and four SIMD groups. Scheduling adjacent heads does not guarantee cache
reuse.

On the 96 GiB M2 Max with simulated 16 GiB selection and a 12 GiB guard,
all four cases passed at 10.88 GiB peak charge. Service readiness took
24.49 s and the first complete Agent action took 84.78 s from launch.
A separate CPU workload was active. The earlier reader was measured
at a different time. These observations cannot isolate a kernel effect.

| Job | Cold tokens, zero hits | Cold prefill | First action after request | Reused + new input | Output / API time | Output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent | 27,703 | 59.57 s | 60.29 s | 27,587 + 1,024 | 360 / 10.85 s | 33.17 |
| Code | 27,761 | 59.84 s | 61.48 s | 27,628 + 1,024 | 341 / 10.97 s | 31.09 |

Each warm turn came after a separate cold history and a verified receipt.
The 32,768-token window reserves 4,096 output tokens. Both cold actions
missed 40 s and both warm turns cleared 30 output tok/s through stream
completion. Code had only 0.40 s of headroom. Neither the earlier 187/200
tool score nor a general speed guarantee transfers to this module.

```sh
d=docs/performance/experiments/mac16-gqa
uv run --locked python scripts/check_mac16_gqa.py "$d"/attempts/* | diff - "$d/audit.json"
```

### AX-03 · Explicit KV reuse and rounding, 2026-12-20 local time

The private sparse-attention probe isolates one F16 operation on a 96 GiB
M2 Max. It uses deterministic FP32 queries, two KV heads, 16 query heads,
a width of 256 and a shared mask. Each query has at most 2,051 live rows
out of 28,672, padded with invalid indices to 2,080. The previous
[model dispatch](experiments/mac16-gqa/review.json) supplied the shape.
This probe uses synthetic values and excludes index construction, model
execution, API time and startup.

| Change | 2,048 rows, median GPU ms | 1,024 rows, median GPU ms | Decision |
| --- | ---: | ---: | --- |
| [One / two / four heads per group](experiments/mac16-share-kv/review.json) | 69.88 / 91.90 / 142.20 | 35.70 / 46.57 / 72.57 | Reject both groups |
| [Register accumulation](experiments/mac16-register-kv/review.json) | Failed bitwise parity at warmup | Unmeasured | Reject |
| [Rescale via shared memory, stock / stripe 2 / stripe 4](experiments/mac16-rounded-kv/review.json) | 70.69 / 66.58 / 67.09 | 82.76 / 84.55 / 81.84 | Reject. The second control varied widely |
| [Scoped FP32 contraction control, stock / stripe 2 / stripe 4](experiments/mac16-contract-kv/audit.json) | 70.72 / 67.54 / 60.44 | 36.77 / 31.73 / 30.10 | Only stripe 4 qualifies for a private model trial |

A stripe is the number of successive keys processed in the unrolled
inner loop. The last kernel keeps one query head per group, broadcasts
indices and probabilities across SIMD lanes and uses 4,128 bytes of
threadgroup memory versus 7,680 in the control. It disables contraction
only where the running output is rescaled and added to new values.
This preserves the reference rounding boundary on the tested inputs.

All 42 dispatches in the last experiment passed bitwise checks, guards
and an independent single-live-row check. Stripe four won all six pairs
at each size. Its median GPU interval was 14.54% and 18.15% shorter
respectively. The control spread ratios were 1.087 and 1.185 against a
1.20 ceiling. CPU activity averaged 34.04% against a 60% ceiling. Compare
within each row only. No other model path or default changed.

```sh
d=docs/performance/experiments/mac16-contract-kv
uv run --locked python scripts/check_sparse_kv.py "$d"/attempts/* | diff - "$d/audit.json"
uv run --locked pytest -q tests/test_sparse_kv.py
```

### AX-03 · Register attention in the full reader, 2026-12-20 local time

The [private integration](experiments/mac16-stripe/audit.json) loaded
the four-wide F16 kernel from the preceding probe. The first recorded
dispatch used 2,048 query rows, a 2,051-key upper bound and four SIMD
groups. The host kept the stock scratch allocation and selected the new
pipeline only for the guarded 1,024 and 2,048 row shapes. Decode kept
its original pipeline. All four tasks passed. Across 12 calls the recorded
tool names, arguments, visible results, token counts and cache lengths
matched the [earlier reader](experiments/mac16-delta-paired/audit.json).
This comparison excludes random transport IDs and cannot establish
bitwise parity for every hidden activation.

| Job | Cold tokens, zero hits | Prefill | First action after request | Reused + new input | Output / API time | Output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent | 27,703 | 44.49 s | 45.13 s | 27,587 + 1,024 | 360 / 9.676 s | 37.21 |
| Code | 27,761 | 47.24 s | 48.65 s | 27,628 + 1,024 | 341 / 9.037 s | 37.73 |

The 96 GiB M2 Max simulated the 16 GiB profile with a 12 GiB engine
guard. Peak charge was 10.87 GiB. The 32,768-token window reserved
4,096 tokens for output. Readiness took 22.00 s. Launch through the first
Agent action took 67.13 s. Both warm requests cleared 30 output tok/s
including incremental prefill. Cold actions missed 40 s by 5.13 and
8.65 s even after readiness. This is a single source run with uncontrolled
OS file caching. The [screening rule](experiments/mac16-stripe/plan.json)
allows a fresh crossover in both orders. Historical timings cannot
attribute a speedup to this kernel. Tool safety, physical 16 GB and
signed-build qualification remain open. No default changed.

```sh
d=docs/performance/experiments/mac16-stripe
uv run --locked python scripts/check_mac16_stripe.py "$d"/attempts/* | diff - "$d/audit.json"
uv run --locked pytest -q tests/test_mac16_stripe.py
```

### AX-03 · Matched register crossover, 2026-12-20 local time

**Keep the stock reader.** The [four-process crossover](experiments/mac16-stripe-crossover/audit.json)
replaced the historical comparison with a fresh stock reader on either
side of two independent candidate launches. The candidate changed cold
prefill time by +3.11% and +0.82% on Agent, and by −0.67% and +1.58% on
Code. None of the four comparisons met the [2% reduction rule](experiments/mac16-stripe-crossover/plan.json).
The earlier synthetic result does not establish an end-to-end improvement.

| Order | Ready / launch to Agent action (s) | Job | Prefill (s) | First action (s) | Follow-ups (s) | Cold output tok/s | Warm output tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 · Stock | 12.58 / 57.00 | Agent | 43.78 | 44.42 | 1.07 | 1.41 | 37.35 |
| 1 · Stock | | Code | 46.46 | 47.88 | 1.20 | 2.14 | 37.24 |
| 2 · Stripe | 14.53 / 60.31 | Agent | 45.14 | 45.78 | 1.04 | 1.37 | 39.00 |
| 2 · Stripe | | Code | 46.15 | 47.52 | 1.15 | 2.16 | 38.54 |
| 3 · Stripe | 9.30 / 54.56 | Agent | 44.64 | 45.26 | 1.02 | 1.38 | 39.17 |
| 3 · Stripe | | Code | 45.52 | 46.86 | 1.16 | 2.19 | 38.83 |
| 4 · Stock | 12.28 / 57.19 | Agent | 44.27 | 44.91 | 1.02 | 1.39 | 39.05 |
| 4 · Stock | | Code | 44.82 | 46.16 | 1.15 | 2.22 | 38.82 |

All 16 tasks passed. The [48 calls](experiments/mac16-stripe-crossover/attempts/20261219T173056Z-9e654fbb/cases.json)
matched the frozen visible results, arguments, token counts and cache
lengths. Cold throughput divides 64 Agent or 105 Code output tokens by
all three API calls including zero-hit prefill of 27,703 or 27,761 tokens.
Warm throughput divides 360 or 341 output tokens by the final streamed
request through completion, including exactly 1,024 new input tokens
after 27,587 or 27,628 reused tokens. Only the warm cases cleared 30 tok/s.
The 32,768-token window reserved 4,096 tokens for output.

The M2 Max had 96 GiB and simulated 16 GiB selection. The 12 GiB guard
peaked at 10.87 GiB. Host CPU activity averaged 13.29–14.41% by arm.
OS page caching and other GPU work were uncontrolled. Both candidate
dispatch markers matched the expected shape. The study does not qualify
tool safety, a physical 16 GB machine or a signed installer.

```sh
d=docs/performance/experiments/mac16-stripe-crossover
uv run --locked python scripts/check_stripe_crossover.py "$d"/attempts/* | diff - "$d/audit.json"
uv run --locked pytest -q tests/test_stripe_crossover.py
```

### AX-01/05 · Can argument checks prevent unwanted actions? 2026-12-20

**Reject all three global vetoes.** This [offline replay](experiments/mac16-action-evidence/attempts/20261219T180139Z-788e71fc/cases.json)
used the [original 200 positive and 30 negative requests](experiments/mac16-serial-actions/audit.json).
It preserved every first response, error and grade. No function ran.
A filter could see the user message, the proposed call and the advertised
schema. It could never see the case ID, reference answers or grade.

| Hypothetical check | Visible unwanted calls caught / 4 | Correct positives withheld | Correct first calls retained / 200 |
| --- | ---: | ---: | ---: |
| Closed names, required fields, recursive types, enums and numeric maximum | 0 | 1 | 186 |
| Above plus required string literals | 1 | 31 | 156 |
| Above plus required numeric and boolean literals | 2 | 60 | 127 |

These are counterfactual counts. The observed first-call grade remains
187/200. Of 198 proposed positive actions, 197 selected the expected
operation. Ten of those 197 failed their arguments. Two other positive
requests stopped without a call. No positive was blocked by the reader
or truncated. The twelve incorrect fields included two spacing differences,
two exponent notation differences, one casing difference, one factor of
100, one omission and five other values. No normalization earned credit.

Twenty-one negatives finished without calling. Four complete unwanted
calls reached the API. The reader blocked one more partial proposal.
Four other replies ran out of tokens. This gives five raw unwanted
proposals and five truncations with one overlap. No hypothetical veto
changes those totals. Matching every required literal still allowed a
grocery search for a bakery request and a time-difference operation for
a distance request. Conversely, closing every object rejected a valid
subject-to-grade dictionary whose keys were intentionally open.

The checks cover a schema subset and provide no evidence of native
generation constraints. The original measurement simulated 16 GiB on
a 96 GiB M2 Max. This replay adds no hardware, latency or release result.
The next selection test should keep argument literals fixed while varying
the requested result, then vary missing inputs independently.

With the pinned BFCL data present, reproduce the ledger offline with

```sh
d=docs/performance/experiments/mac16-action-evidence
dir=$(mktemp -d)
uv run --locked python scripts/analyze_mac16_actions.py "$dir/replay.json"
cmp "$dir/replay.json" "$d"/attempts/*/cases.json
rm "$dir/replay.json"
rmdir "$dir"
uv run --locked pytest -q tests/test_mac16_action_evidence.py
```

### AX-02, AX-03 and AX-12 · Running-service budgets, 2026-12-20

The [offline replay](experiments/mac16-steady-budget/review.json) checks
four source readers, each with two independent zero-hit requests following
an unrelated primer. It excludes launch and the first weight load. All eight
initial prefills alone exceeded the 40 s deadline (40.089–48.666 s).
At the other observed costs, the two tasks need roughly 704–705 and
719–720 input tokens/s respectively. The exact exclusive bounds are in
the [per-task ledger](experiments/mac16-steady-budget/attempts/20261219T185457Z-416fb19f/cases.json).

The eight 1,024-token updates all passed 30 output tok/s with 318–360
output tokens. A short action warrants its own measurement. For example,
the observed first Agent action used 33 output tokens. At that length,
30 output tok/s allows 1.10 s for the entire request. The measured Agent
updates spent 1.94–2.33 s on prefill alone. If prefill stayed that high,
even instantaneous decode would miss the deadline. This is a conditional
bound. The short continuation has not been timed. Keep the existing test
and add a separate short action with latency, actual output count and rate.

These are simulated 16 GiB profiles on a 96 GiB M2 Max with a 12 GiB
engine cap. Replay without model weights using
`uv run --locked pytest -q tests/test_mac16_steady_budget.py`.

### AX-02 and AX-05 · Short operations after a 1K update, 2026-12-20

The [new fixture](../../scripts/mac16_short_action.py) preserves the
earlier history and receipt, then changes the authoritative ticket or
requests a different single-line edit. Both operations are named in the
prompt. This tests argument grounding and latency. The final tool result
is verified locally, with no fourth model call or external side effect.

**Timing rejected due to host load.** The machine was mostly idle at
admission but averaged 88.93% CPU busy during the trial, above the 60%
limit. These are [diagnostic intervals](experiments/mac16-short-action/audit.json)
on a simulated 16 GiB profile, not a representative speed or a comparison
with the earlier runs. Both exact actions and receipts passed.

| Job | First action | Receipt | Reused + new | New action prefill | New action wall | Output | Output tok/s | Three-call tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent | 62.75 s | 0.74 s | 27,587 + 1,024 | 2.55 s | 3.32 s | 33 | 9.93 | 1.30 |
| Code | 63.94 s | 0.86 s | 27,628 + 1,024 | 2.54 s | 4.14 s | 68 | 16.43 | 2.32 |

Run `make perf-mac16-short-lint` for the separate per-action and load
checks. This research gate intentionally fails on the recorded attempt.
Recheck CPU load before each history in the next isolated trial.

### AX-02 and AX-12 · Load-qualified short operations, 2026-12-20

The [repeat](experiments/mac16-short-admission/audit.json) used the same
stock reader, expert pack, prompts, outputs and cache boundaries. All four
admission checks used three consecutive two-second CPU samples. All seven
API calls stayed below 36% host CPU use with normal memory pressure. The
command averaged 20.07%. The earlier busy run cannot serve as a timing
baseline. This remains a 96 GiB M2 Max simulating a 16 GiB profile.

| Job | Zero-hit seed | Receipt | Reused + new | New prefill | Action wall | Output | Output tok/s | Three-call tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agent | 52.01 s | 0.66 s | 27,587 + 1,024 | 2.57 s | 3.26 s | 33 | 10.11 | 1.56 |
| Code | 52.69 s | 0.80 s | 27,628 + 1,024 | 2.49 s | 3.99 s | 68 | 17.04 | 2.78 |

The two new actions and both initial receipts were correct. The prefill
alone exceeded each complete request budget. The separate short gate now
uses this repeat. The bulk structured-report rates cannot stand in for
short actions.
