# Literal whitespace in long IQ2 edits

A line edit has two independent requirements. The tool must receive the
strings the user requested, and the resulting file must be correct. In the
[failing reference sweep](32k-cold.md#shorter-format-cue-and-long-restores),
the IQ2_XXS tool call copied the four spaces before both return statements
from the Python snapshot. The user had asked for the statements without
indentation. Both pairs below could produce the same final file.

| Contract | JSON string for `old` | JSON string for `new` |
|---|---|---|
| Statement only | `"return amount > 8371"` | `"return amount >= 8371"` |
| Entire line | `"    return amount > 8371"` | `"    return amount >= 8371"` |

The streaming adapter joins the argument fragments. We observed extra spaces
in the returned values. This does not isolate quantization as the cause.
Trimming generated strings would corrupt the second operation. Accepting
either form based on the final diff would hide a tool contract violation.

## Diagnostic

[Plan](experiments/qwen-iq2-spacing/plan.json) · [All twelve cases](experiments/qwen-iq2-spacing/attempts/20261217T201026Z-f3495468/cases.json) · [Review](experiments/qwen-iq2-spacing/review.json)

The control and each proposed example ran once per task. The opposite edit
changed only the requested whitespace. A pass also required exact JSON
after the tool returned and a correct receipt on the next turn.

| Private renderer | Statement only | Entire line | Unrelated Agent |
|---|---|---|---|
| Original | Extra spaces | Fenced JSON | Pass |
| Contrast | Pass with 27,757 cached tokens | Pass | Fenced JSON |
| First character | Pass | Pass | Fenced JSON |
| Example edit | Pass | Pass | Fenced JSON |

All other initial requests had zero cache hits. We rejected all three
unconditional changes. The first-character example was the first candidate
that passed both edit contracts from cold prompts.

## Scope and safeguards

The private GGUF request gets one fixed example using `let x = 1` after
the first user message mentioning indentation or leading whitespace in
English or Chinese. It never interpolates input text, tool results, a file
name or an expected answer. The rule is restricted to IQ2_XXS with tools,
reasoning off and at least 16,384 rendered input tokens. The worker measures
the candidate again and skips the example if it would reduce the requested
output allowance. The public messages, generated arguments, caller scope and
original grader stay unchanged.

This is a formatting hint. An incidental mention in a user-supplied document
can also trigger it. Clients should still check exact tool arguments and the
resulting diff before applying edits. The two opposite tasks share one file
and one operator change. They do not establish general editing accuracy.

## Source CLI

Use a provisioned Metal Mac with at least 32 GiB of physical memory, the
patched reader with Splash PLE and the verified IQ2_XXS snapshot.

```sh
evoninfer serve --gguf-prefill iq2-32k --total-mib 24576
```

The explicit pilot uses one slot, a 32,768-token window, a 256-token
microbatch, a 64 MiB row cache and two recurrent checkpoints. It requires
at least 24 GiB for the engine and 8 GiB outside it. Drafts, CPU-only mode,
Recirculation and manual batch overrides are incompatible. Check the startup
report for the live weights, window and budget. Set `reasoning_effort` to `off`
on the tool request. Automatic GGUF selection retains the 16,384
context cap. There is no new installer qualification.

The measured matrix used the isolated study launcher at `51f7996`, which
overrides the GGUF window in the child. The explicit source CLI was added
after the measurement. To check that separate path with actual host detection
and a temporary state directory, run the following from a provisioned source
tree while the model is idle.

```sh
uv run --locked --extra inference python scripts/smoke_iq2_edits.py
```

This functional check verifies the startup report, both three-turn Python
operations and two cold TypeScript tool calls. The latter change the path,
language, function, property names and indentation width. No generated code
is executed. The TypeScript checks cover the action only.

On 2026-12-17 UTC the source CLI passed both Python operations and both
TypeScript actions on the 96 GiB M2 Max with a 24 GiB engine limit. Each
TypeScript request started with 27,796 tokens and no cache hit. The tool
received `lib/network/retry.ts` and these exact values.

| Two-space policy | JSON string for `before` | JSON string for `after` |
|---|---|---|
| Omit | `"return attempt < 3;"` | `"return attempt < 5;"` |
| Preserve | `"  return attempt < 3;"` | `"  return attempt < 5;"` |

These extra functional checks are separate from the measured matrix.

## Reference Mac

One 38-core GPU M2 Max with 96 GiB ran the five profiles. The smaller tiers
use simulated RAM detection with real engine limits. The 32 GiB profile
used a 24 GiB guard. All requests used one client, greedy sampling,
reasoning off and 4,096 tokens reserved for output. Cold means no initial
prompt hit. The model had already passed startup checks. Output rate counts
completion tokens divided by all three API wall times including prefill.

The IQ2 Agent action retained 27,703 input tokens. The statement-only edit
grew from 27,761 to 27,824 tokens. The separate full-line control used
27,831 tokens with no initial hit. Both returned receipt `c170969b0b48`
and recalled it exactly. The additional control stays outside the ten
primary cases and the eight warm Q4 repeats.

### Cold tasks and separate warm restores

[Full case ledger](experiments/qwen-iq2-spacing-matrix/attempts/20261217T202230Z-572d3099/cases.json) · [Plan](experiments/qwen-iq2-spacing-matrix/plan.json) · [Review](experiments/qwen-iq2-spacing-matrix/review.json)


| Tier and path | Task | First input | First hit | Prefill s | First s | Follow-ups s | Follow-up hits | Output tok/s | Peak GiB | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 64 target | Agent | 27,703 | 0 | 48.77 | 49.34 | 0.91 | 27,736 / 27,817 | 1.21 | 33.89 | Pass |
| 64 target | Code | 27,761 | 0 | 50.59 | 51.63 | 1.06 | 27,829 / 27,916 | 1.94 | 33.89 | Pass |
| 64 auto | Agent | 27,703 | 0 | 53.46 | 54.11 | 0.84 | 27,736 / 27,817 | 1.11 | 34.80 | Pass |
| 64 auto | Code | 27,761 | 0 | 55.47 | 56.98 | 1.16 | 27,829 / 27,916 | 1.75 | 34.80 | Pass |
| 96 auto | Agent | 27,703 | 0 | 53.95 | 54.58 | 0.84 | 27,736 / 27,817 | 1.10 | 51.68 | Pass |
| 96 auto | Code | 27,761 | 0 | 55.26 | 56.62 | 0.93 | 27,829 / 27,916 | 1.77 | 51.68 | Pass |
| 32 auto | Agent | 27,703 | 0 | 55.79 | 56.43 | 0.99 | 27,735 / 27,788 | 1.11 | 12.38 | Pass |
| 32 auto | Code | 27,824 | 0 | 56.93 | 58.41 | 1.45 | 27,891 / 27,950 | 1.75 | 12.38 | Pass |
| 16 auto | Agent | 27,703 | 0 | 49.06 | 49.80 | 1.10 | 27,735 / 27,788 | 1.26 | 10.41 | Pass |
| 16 auto | Code | 27,761 | 0 | 49.74 | 51.00 | 1.38 | 27,828 / 27,887 | 2.00 | 10.41 | Pass |

#### Warm repetitions only

Each row is a complete three-turn repetition. Each pair followed the
corresponding cold task on the same runtime and owner. The minimum for the
first restore is 24,000 tokens. Repetitions cannot replace failed cold
attempts or count toward the cold performance target.

| Tier | Task | Repeat | First hit | First s | Follow-ups s | Output tokens | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| 64 | Agent | 1 | 26,624 | 3.40 | 0.97 | 61 | Pass |
| 64 | Agent | 2 | 26,624 | 3.10 | 0.83 | 61 | Pass |
| 64 | Code | 1 | 26,624 | 4.03 | 0.92 | 102 | Pass |
| 64 | Code | 2 | 26,624 | 4.55 | 0.94 | 102 | Pass |
| 96 | Agent | 1 | 26,624 | 3.16 | 0.90 | 61 | Pass |
| 96 | Agent | 2 | 26,624 | 3.51 | 0.81 | 61 | Pass |
| 96 | Code | 1 | 26,624 | 4.50 | 0.93 | 102 | Pass |
| 96 | Code | 2 | 26,624 | 4.07 | 0.92 | 102 | Pass |
