# Release and website requirements

Before a performance record attempt, commit an experiment plan specifying the control, proposed change, metric, frozen inputs and decision rule. Use the performance journal to preserve each attempt, including failed warmups and unsuccessful candidates. Record what the evidence supports, uncertainty, engineering decision and next experiment. Bind every new public peak to its reviewed case ledger. Report independently repeated performance and exact signed-artifact qualification separately from an observed maximum. Run `make perf-journal-lint` and `make site-lint`. [Performance experiments](docs/performance/README.md)

For new Agent and Code performance evaluations, run `make perf-32k-lint`
with the reviewed [32K task ledger](docs/performance/agent-code-32k.md).
Require a 32,768-token active window, 27,500–28,672 actual input tokens and
4,096 reserved output tokens on every turn. Grade the action, tool receipt
and follow-up separately. Report first-request and follow-up latency, cache
reuse and end-to-end throughput. Retain failed attempts and distinguish
physical machines from simulated memory inputs. Short probes continue to
serve daily usability checks only.

From 2026-12-20, require each uncached 32K Agent and Code first action
through stream completion to take at most 44.0 seconds, without rounding or
pooling. Exclude service launch, initial weight loading and an independent
primer. Verify zero initial prefix reuse in two distinct service processes.
Preserve the original verdicts of studies registered under the 40-second
target. Check every exact 1,024-token increment separately above 30 output
tokens per API second. Neither speed gate overrides accuracy or safety.

For 16 GiB tool qualification, require at least 186 correct first calls
out of 200 distinct BFCL V4 multiple cases (93%). Count failures without
retry credit. Keep the no-unwanted-action check and both 32K tasks
independent. New full-cohort plans must pin the frozen case grader
as `gate` (`scripts/tool_accuracy.py`) and the active policy as
`qualification` (`scripts/tool_qualification.py`).
Preserve historical plans and receipt scores under their original thresholds.
Run `make perf-tool-accuracy-lint TOOL_ATTEMPT=PATH` on the measured attempt.

For daily Mac releases, including previews and rebuilds, run the usability qualification on the exact signed, stapled DMG. Check offline startup, model discovery, a complete streamed answer and one graded agent tool round trip. Publish the artifact identity and results in `website/public/releases/<tag>.json`. Keep the previous measured tag, kernel-source identity and checksums of both original ledgers. Unchanged kernel inputs require only the usability run. A new kernel can ship with its usability results while a separate study measures its performance. Attribute every timing to the exact build tested. Ordinary `make lint` checks the website and source. The independent performance project uses `make perf-lint`.

For a new signed-installer performance measurement, run all four frozen CI-ticket seeds from the signed image on the reference M2 Max. Preserve failures, input fingerprints, tag, source, image SHA-256, measurement time, hardware and cases in `website/public/benchmarks/<tag>.json`.

The homepage highlights the best measured, fully correct two-seed recurrent run on the 38-core GPU, 96 GiB M2 Max. Require both seeds (2609 and 2610), 16 tickets per seed, one client, identical runbook and grading, low reasoning and the same history-hint settings. Derive the peak from the pooled wall time and all 32 verdicts. Show the profile, date, client count and denominator next to it. Report the fastest individual seed separately with its own 16-ticket denominator. When measuring a signed installer for a performance claim, run it through this protocol and publish every verdict, including failures. Store its record in `website/public/benchmarks/recurrent/<tag>.json`.

The homepage and the Mac runtimes panel both lead with the same fully correct, single-client reference-Mac record. The four-client chart and project table use the same measured profile, 32 case fingerprints, score, P95, date and source. Show the build type alongside each result. Register new paired timing reports in `website/four-client-profiles.json` and bind cache-enabled nanoattention to its latest matching control. Retain downloadable installer records separately with their tag and timestamp. Never label a source-build record as an installer result. Each workload has its own date, units and evidence link.

Edit `website/index.html.in` and run `make site-render site-lint`. A release with missing qualification, untraceable figures, a stale page or a mismatched asset fails acceptance. Before publishing the draft check the tag and final image with `scripts/site_evidence.py --tag TAG --image IMAGE`. A production Vercel build must also compare the latest public GitHub Mac release, including previews, with the qualified source and asset. Verify the production alias and case ledger with `scripts/site_evidence.py --deployed` after publication. The release is complete when the live check passes.

Promote a draft with `scripts/publish_mac_site.py`. This command verifies the hosted macOS check against the exact DMG digest, attaches the website commit and case-ledger checksum to the release, deploys that revision, and verifies the public alias. The published-release workflow independently reads that receipt and checks the live deployment.

Starting with 0.2.0, qualify the Work, Server and Usage interfaces from the
final signed DMG with `scripts/capture_mac_release.py`. Capture a real file
read, a real restart and activity by two named keys, including a narrow Usage
view. Publish the same versioned captures on the homepage, release article,
default-branch README and GitHub Release. Run `make release-lint` before
promotion. The publisher reads the live default branch and GitHub asset,
binds the capture manifest to the release receipt and checks production after
deployment. A website-only update must reference the shipped client source.

Run `make ui-lint` for console and native chrome changes. The required Linux
and macOS checks exercise layout inside each field, title bar spacing and
engine actions. From 0.2.1, the signed release gallery also includes Model
setup and Settings with their rendered bounds. Review the captures at their
actual sizes before promotion. See [Interface acceptance](project/release.md#interface-acceptance).

Starting with 0.3.1, the signed client must also answer a first-turn greeting
and read a random file receipt in that conversation on an 8,192-token,
target-only server with a 4,096-token output cap. Include the effective
profile and model call token counts in the capture manifest.

From 0.4.0, verify the bundled Lightpanda version under network denial. The signed Work check also opens the Browser preset on the 8K target-only profile. Approve only its disposable loopback origin, submit once and grade the visible Qwen reply against a private server-issued receipt. Verify the Computer Use helper’s original Developer ID and query its actual macOS permissions. Record permission status separately from native input.

Maintain one English release deep dive in `website/posts/releases/<tag>.html` for every public Mac version, including previews. Use its actual GitHub publication date in UTC and include the user-visible changes and a link to the tagged release. The same source feeds the homepage, Blog, web changelog and repository changelog. A missing entry or stale generated page fails `make site-lint`. Dated comparisons identify the workload, build and limitations and link to the measured cases. Best practices must work entirely on the user's Mac after provisioning, explain any connected staging step and provide a locally observable acceptance check. [Editorial workflow](website/README.md#publish-an-article-or-release-note)

Every article needs a visible evidence figure with a descriptive alternative, a caption and a primary source. Generate measured figures from their dated records with `make site-figures`. Label comparisons as reference-Mac measurements, loader checks or documented workflows. Record publication and revision dates separately from the date of a software release. Maintain canonical URLs, source-linked structured data, an image sitemap and a feed through the same static render. Run `make site-render site-lint` and verify the live pages and images before announcing a website update.

For an additional 40% claim over the current EvonInfer source build, run
`make perf-uplift-lint UPLIFT_EVIDENCE=FIRST UPLIFT_REPEAT=SECOND` on two
independent reviewed crossover ledgers. Compare each development and holdout
cohort to both the frozen EvonInfer control and its fresh matched control.
All 64 candidate tickets must pass and P95 must stay within both controls.
The broad workload gate and signed-artifact checks apply separately.

For the 16 GB Mac profile, report total physical memory, the engine cap,
the macOS reserve and SSD storage separately. Run the two pinned IQ1_S shards
through `scripts/qualify_paged_model.py`. Preserve the streamed answer, graded
tool result and peak resident memory. Identify physical Macs, virtual Macs and
larger hosts running under a cap in each report.

Qualify built-in Browser use and Computer use from a regular Work conversation.
Exercise first-use consent and website revocation. Record an actual native tool
call and the signed helper's macOS permission state.
From 0.5.0, use the shipping Work permissions UI to add a disposable site,
read its fresh reference, remove it and reject the next visit. The site must
receive zero requests after removal. Verify one Calculator selection through
Computer use and record its exact refusal. Distinguish a locked session from
a user declining the app prompt. Show both signed captures on the homepage.
Verify browser consent, one submission, a visible private receipt and
revocation in both 8K Workspace essentials and 64K Standard with DFlash2.
Check that both visits used browser_open, with zero requests before approval
or after refusal. A direct HTTP fetch cannot satisfy browser qualification.

Signed Mac distributions must compile the portable worker and inferd library
from the release checkout and verify both staged binaries before signing.
Run the signed first-edit checks with the optional Agent throughput profile.
Reject unknown token sources even when the answer and acceptance count match.

For v0.8.0 only, the release owner accepted the first Code observation
of 45.99200441688299 s in mac16-adaptive-release44. Retain the failed
44-second verdict. Run scripts/check_080_freeze.py to replay the exact
exception. No other observation, future release or safety gate inherits it.
Keep the refitted model and experimental tool policy out of automatic setup.

From v0.8.0, include desktop/updates/<version>.txt with one short headline
and two or three user benefits. Sign the same plain text into the app and
feed. Exercise notice routing, controls and light/dark previews before signing.
