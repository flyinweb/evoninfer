# NANO-021 · Native reference parity on M2 Max

**Priority** P1 · **Owner** Runtime · **Milestone** Validation

The full native suite exercises both production paths and other upstream architectures and models. See the numerical comparison table in the technical report for exact totals and test identities. Keep the public release gate open until each discrepancy has a supported hardware scope or a verified fix.

**Reproduce.** Build the pinned stock revision and the fused checkout using Zig 0.17.0, Lean 4.35.0 and ReleaseFast. Run `zig build test-mega --summary all` for stock and `make native-test` for the fusion. Use the same Apple GPU, OS build and toolchain for both runs. Record reference, measured value, test name and seed.

**Acceptance.** All production-selected Qwen kernels meet their reference tolerances. Any inherited off-path failure has a documented and independently verifiable hardware constraint. Keep full-suite failures visible in CI.
