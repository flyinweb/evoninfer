# Release checklist

Complete this checklist for the exact revision and hardware named in the technical report. Use the [issue board](STATUS.md) for current state and ownership.

- [ ] Resolve all P0 issues. Review every open P1 with the release owner.
- [x] Reproduce the clean-checkout setup, fixture self-test, lint, API contracts and browser workflow.
- [x] Build and test native Rust, Zig, Lean and Metal on a supported Apple silicon Mac; record every failure against clean upstream.
- [x] Verify real OpenAI SDK calls, Pi tool execution, cold/warm long-prefix parity and each advertised benchmark.
- [x] Match input hashes and passing case identities before advertising a throughput improvement.
- [x] Generate the desktop app, verify its signature, open its native window, verify its sidecar and verify the mounted image.
- [x] Check original Apache-2.0 terms, upstream notices, model download terms and source archive contents.
- [x] Render and review the technical report, product report, documented limitations and public guides on the reference Mac.
- [x] Publish the source repository and enable [private security reporting](../SECURITY.md#reporting).
- [ ] Verify the exact commit selected for a tagged release in [GitHub Actions](https://github.com/flyinweb/evoninfer/actions/workflows/quality.yml).
- [ ] Developer ID sign, notarize, staple and validate on a clean second Mac before public distribution.
- [ ] Publish the tagged source and signed artifacts only after maintainer authorization.

## Before signing

Run `make ui-lint` before building the distribution image. It starts with
the locked console formatter used by the browser job. Check the same source
revision again after any fix. Run the signed gallery when Work requests have
drained. A restart must return a successful response and a new runtime ID.
Never discard an active request to take a screenshot.

## Checks on a release tag

The Git tag identifies the client source used for signing. The installer digest,
screenshots, update feed and qualification are committed after signing. On a Mac
tag push, CI downloads `website-provenance.json` from that release and verifies
the client tree, source commit, installer digest and qualification checksum.
Only `website/`, `README.md` and `CHANGELOG.md` come from the recorded website
commit in the disposable checkout. Tests, packaging code and the client stay at
the tag. Missing evidence or a mismatch fails the job. Branch and pull request
checks use their own checkout, and the published-release job verifies the live site.

## Interface acceptance

In the 0.2.0 setup wizard, the page fitted a 1280-pixel window while a checkbox occupied 319 CSS pixels and its label extended 68 pixels past the field. The page-level overflow check passed. In a delayed estimate, a user could type 32768 into the next field and see it revert to 65536 as focus moved back to the checkbox. These failures require checks on individual controls in the middle of an interaction.

For a reported visual defect, reproduce it in the same workspace, engine state and window width. Record the old measurement or capture, apply the fix, then exercise the actual control with a pointer and keyboard. Review the signed build at normal viewing size.

| Surface | Acceptance |
| --- | --- |
| Model setup | The DFlash2 checkbox keeps its native width. Its text stays beside it, inside Configuration, with the checkbox center inside the label’s vertical bounds. At 1199 CSS pixels the enabled, unchecked Q4 option fits on one line. The Download connections and Weight package selectors have the same rendered height within one CSS pixel. Selecting Q3 disables DFlash2. Updating the estimate preserves focus and typed values in the next field. |
| Work and Server | The native title bar reserves space after the traffic lights and between the two choices. The whole tab responds to clicks and keyboard selection. |
| Server commands | Offline, restartable and externally managed engines expose the corresponding action and accessible name. The desktop toolbar stays compact. |
| Settings | The window material shows around the rounded setting groups in both color schemes. |

`make ui-web-lint` runs WebKit and Chromium at 320, 390, 800, 1024, 1199 and 1280 CSS pixels. Install the browsers once with `uv run playwright install chromium webkit`. Set `EVON_VISUAL_EVIDENCE` to a directory to retain the screenshots. On macOS, `make ui-lint` also opens a real AppKit window and exercises its title bar at two widths. Required pull request checks run both parts.

The release gallery records the signed image digest, measured Model setup geometry and Settings appearance. Releases after 0.2.1 also record the unchecked Q4 row at 1199 CSS pixels from the signed client. Opening the screenshots catches aesthetic issues that fit inside otherwise valid bounds. Daily interface fixes use the signed usability qualification described in [the release rules](../AGENTS.md).

### Qualifying a Mac with 16 GB total

Start the signed installer on the system under test. In **Server → Model setup**, record the detected installed memory, the recommended model, the engine limit, the SSD weight size and the memory left for macOS and apps. Run the [disk-backed model and Work check](../docs/model-setup.md) with the pinned IQ1_S files. Keep the per-call status, both Work turn times, peak API and worker resident memory and the system swap samples.

The qualification record names the exact installer and identifies a physical Mac, a macOS guest or a larger Mac with an engine limit. Attach the measured report, the Model setup recommendation and the Engine ready capture to the release gallery for a whole-system 16 GB run. The publisher verifies their digests. A physical hardware claim also requires the nonvirtual hardware identifier from the machine that ran the checks.

### Signed self-check evidence

From 0.6.0, run the signed client capture with a live local endpoint. The
capture opens Self-check after the restart and requires a streamed answer,
two tool requests, a fresh receipt and a verified current engine. Compare the
downloaded JSON with the latest entry in the disposable workspace. Reject
local paths, credentials or a raw runtime ID. Publish the screenshot and
check statuses in the gallery. The endpoint cannot verify files. The overall
report must remain partial even when both live tasks pass.

For the 0.6.0 reader change, pass the pinned GGUF snapshot root as
`--paged-library` to `scripts/qualify_mac_release.py`. Keep the actual host
memory, the engine limit and peak resident bytes in the qualification.
