# EvonInfer four-client research profile

This optional archive freezes the M2 Max source experiment alongside EvonWork 0.3.0. The signed application's Standard and Agent throughput profiles remain available on supported Macs. This research worker targets a 96 GiB M2 Max with 38 GPU cores and macOS build 25G83. The original measured executables are in `measured/`. The launcher uses copies signed with Developer ID for macOS library validation. Apple accepted the runnable copies in a separate notarization submission. The Metal archive is byte-identical to the measured archive. The release's notarization and daily usability receipt apply to the EvonWork DMG.

Install EvonWork and provision the Qwen4 Q4 target and DFlash2 in Model setup. Stop the active local server before starting the research profile. From the extracted directory:

```sh
./M2-Max-Agent.command --group-ready-prefix
```

The server uses the normal local owner credential and OpenAI-compatible loopback API. Omit the flag to use the owner-warm control. Use Control-C to release the model. Set NANO_TARGET_DIR and NANO_DRAFT_DIR if your verified weights live outside the normal model directory. This foreground research launcher is separate from the app's managed login service.

In the final two eight-ticket seeds, the grouped implementation reached 53.59 and 54.18 correct jobs/min against 52.62 and 53.15 for the matched private owner. All 48 tickets across six services passed. The holdout P95 increased by 0.021 seconds against the private owner. The candidate missed its 5% screening threshold. The broader 40% target is unqualified.

The original six services, original inputs, build recipe and decision are under `source/docs/performance/experiments/m2max-ready-prefix-submission/`. `identity.json` records the source revision, the measured and runnable file hashes, and the executable notarization submission. The launcher verifies its native inputs before opening the listener.
