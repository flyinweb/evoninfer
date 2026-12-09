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
