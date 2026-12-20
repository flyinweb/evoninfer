# Local inference selection and self-checks

Available in EvonWork 0.8.0 for Apple silicon. [Signed self-check and export verification](../website/public/assets/releases/v0.8.0/capture.json)

The [use case picker](model-setup.md#pick-a-use-case) applies a recipe for the task you choose. The report preserves the chosen name or shows **Custom settings** after manual overrides. Calibration requires separate local runs.

## Check this Mac

Open **Server → Diagnostics → Self-check**. You can also reach this page
from Overview or **View full report** in Model setup.

- **Run preflight** checks the last verified weight selection with saved limits.
  On a new Mac it checks the hardware recommendation.
- **Run live check** sends a fixed streaming prompt and a sample tool task to
  the running local engine. It does not inspect model files. **Live tests passed**
  means both tests passed. The exported overall status remains `partial`
  when file or configuration checks were skipped.
- Select a dated report in **History** to see the recorded Mac, selected
  settings, engine observations, memory budget, and recommendations. A
  verified badge applies only to the latest successful check tied to the
  current engine instance. A restart makes that evidence historical.
- Expand **Build and model revisions** to inspect the fingerprints, then
  **Preview exported JSON** to review exactly what **Export JSON** saves.
  Reports are available only with the local engine selected.

To inspect unsaved changes, use **Server → Model setup → Run preflight**.
The wizard checks the proposed
local configuration even if the current action is download only. It looks up
installed readers, memory limits, pressure, context, storage, the API port and
model verification receipts. It never fetches weights, starts inference or
sends prompts during preflight. A file of the expected length alone still needs
verification. A receipt matches the current file signature. Preflight does
not rehash tens of gigabytes on every visit.

Choose **Prepare and start** for a full check. Review the cost before approving
a download or experimental profile. The wizard verifies the selected files,
starts the engine, requires an exact streamed answer of 42 with a stop and end
marker, and grades a tool call with a fresh receipt. It compares runtime IDs
before and after the test. Use **Test running engine** to exercise the endpoint
without preparing files or starting a second worker.

Open **Self-check** or the completed job to inspect checks and export JSON.
The CLI uses the same local report store.

```sh
evoninfer doctor --report > preflight.json
evoninfer doctor --live > live.json
```

The first command uses the last verified launch choices when available,
otherwise the hardware defaults. The second sends test requests to the saved
local endpoint. Neither command targets a selected remote server. A failed
report returns exit code 1. Inspect the JSON status even after exit code 0.

| Status | Interpretation |
| --- | --- |
| pass | Every check passed. |
| partial | At least one check was skipped. An endpoint-only test cannot attest to files on disk. |
| warning | Check a resource, an occupied port or an unverified file before proceeding. |
| fail | Resolve the reported problem and rerun the relevant check. |

A failed launch or live check blocks new tuning recommendations until a
successful local start or live check. A preflight for a hypothetical choice
cannot invalidate an unrelated running engine. The latest ten receipts are
stored transactionally in the private workspace database. The export uses
`evoninfer.selfcheck.v1` and includes hardware, check results, and, where
available, model revisions, client build fingerprint, selected limits,
observed settings, first visible token latency and engine lifetime peak.
Prompts, model replies, file paths, bearer keys and exception text are
excluded. Review hardware identifiers before sharing. Erasing exported files
does not remove the local history.

## Learn from a workload

1. Choose **Local tuning → Enable tuning**. Select Agent work orders
   (`agent-tools`), long iteration (`long-iteration`) or `gsm8k`.
2. Review the hardware baseline and launch it with **Prepare and start**.
   For an already verified local launch, continue with that profile.
3. Use **Calibrate current engine** twice. Each click runs one complete suite
   with reasoning off. Follow the individual grades in **Evaluation runs**.
   A matching complete run started from Evaluations also counts.
4. At an idle point, stop the engine and review a candidate in Model setup.
   Keep the context, slot count, budget, library and workload unchanged.
   Repeat the check and calibration. Return to **Local tuning** for the ranking.
5. **Review profile** fills the form. Review costs and consent before starting.
   Select the hardware baseline to roll back. **Freeze tuning** disables
   collection and ranking. **Reset evidence** also starts a fresh comparison
   history while preserving the original evaluation records.

Only the requested suite contributes to its ranking. This is especially
important when comparing quantization levels. A passing math suite cannot
establish that a variant retained tool accuracy. Test the actual workload.
Ordinary conversations never become training data. Calibration does not
update model weights, restart an active session or download a candidate.

## Selection contract

| Representative installed RAM | Hardware baseline on an eligible Mac | Additional trials |
| --- | --- | --- |
| 16 GiB | IQ1_S, 12 GiB engine budget, one slot | 128-token Metal prompt microbatch with Splash PLE, or CPU reader |
| 32 GiB | IQ2_XXS, 24 GiB engine budget | Smaller Metal microbatch, DFlash2 or IQ1_S |
| 64 GiB | MLX Q4 with DFlash2 at 32K | Alternate checkpoint, target only or throughput profile |
| 96 GiB | MLX Q4 with DFlash2 | Alternate checkpoint, target only or throughput profile |

These are candidate sets. The [Mac matrix](model-setup.md) and the active
memory limits determine eligibility. Each candidate passes the same local
admission checks as manual setup. A busy port prevents launch but permits
comparison. The 128-token trial changes the prompt microbatch only and
requires Metal with the sparse reader. It keeps the n-gram table on disk.
The Q4 alternative uses 512 tokens for the first checkpoint, or 2,048 when
the saved setting is already 512. The hardware baseline stays available.

The evaluator verifies the local runtime at both ends of a run. A change of
engine instance mid-run, missing identity, non-normal pressure at either
probe, cancellation or partial suite earns no evidence. A new launch of the
same build can contribute another complete run. The comparison key includes
the hardware and OS, local build fingerprint, pinned catalog, saved settings,
workload, context, slots, budget and library. Suite digest, ordered case IDs
and reasoning effort must match. The recipe identifies the variable fields.

The ranker considers the latest two distinct complete runs per recipe in the
bounded evaluation journal. A failed case breaks the streak. Both profiles
must pass every case twice. The candidate must reduce median summed case
duration by at least 5% and keep pooled nearest-rank case P95 at or below
the baseline. Among qualifying profiles the lowest median wins. This
operator recommendation is sensitive to competing load and cache warmth.
It does not establish speedup on a release, a global accuracy bound, or
performance on another Mac. Public comparisons use the separate
[performance workflow](performance/README.md).

## Extend the planner

The source-level provider registry in [adaptive.py](../src/evoninfer/adaptive.py)
maps a reviewed target variant to a candidate generator. A generator receives
the hardware profile, local capabilities and saved checkpoint. Yield the
baseline first, then bounded launch field changes. Add any new field to
setup review, launch arguments, the evidence recipe and report allowlist.
Bind a new model to a pinned catalog and reader before registering a provider.
Model selection currently stays within the Qwen4-35B-A3B family.
No external code, prompts or downloaded plug-ins are accepted as policies.

Run `pytest -q tests/test_adaptive.py tests/test_paged_profiles.py tests/test_setup.py`
and `make ui-lint`. Include negative tests for reader support, invalid options,
stale evidence and quality regressions. Check both narrow and desktop WebKit
views and export a redacted report.
