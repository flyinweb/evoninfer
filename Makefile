PYTHON ?= python3

.PHONY: release-lint perf-state-lint perf-short-state-lint perf-uplift-lint site-figures site-render site-lint setup fusion native native-test test lint studio desktop desktop-toolbar-test engine-package reports verify perf-lint perf-measure perf-journal-lint perf-agent-lint perf-workload-lint perf-measure-workloads
setup:
	uv sync --locked --extra inference

.PHONY: ui-format-lint ui-web-lint ui-lint
ui-format-lint:
	npm ci --prefix desktop --no-audit --no-fund
	desktop/node_modules/.bin/prettier --check 'src/evoninfer/static/*.{css,html,js}'

ui-web-lint:
	uv run --locked pytest -q tests/test_console_layout.py tests/test_setup_browser.py

ui-lint: ui-format-lint ui-web-lint
ifeq ($(shell uname -s),Darwin)
ui-lint: desktop-toolbar-test
endif

native:
	$(PYTHON) scripts/build_native.py

native-test:
	$(PYTHON) scripts/build_native.py --test

fusion:
	cargo build --locked --release --manifest-path native/fusion/Cargo.toml --target-dir .build/fusion

test: fusion
	uv run --locked pytest -m 'not browser'
	uv run --locked evoninfer selftest

# All contributors can verify the reference Mac run. Only measurement needs Metal.
PERF_EVIDENCE ?= docs/evidence/performance-gate.json
PERF_OUTPUT ?= .build/performance/latest.json
QUALITY_EVIDENCE ?= docs/evidence/performance-workloads.json
QUALITY_OUTPUT ?= .build/performance/workloads.json

perf-lint:
	$(MAKE) -k perf-journal-lint perf-state-lint perf-short-state-lint perf-agent-lint perf-workload-lint perf-32k-lint perf-32k-cold-lint perf-32k-restore-lint perf-32k-replay-lint perf-thin-lint perf-work-history-lint perf-tool-accuracy-lint perf-mac16-target-lint perf-mac16-short-lint perf-uplift-lint

# Replay the reviewed Work pressure trial without starting an inference worker.
WORK_HISTORY_ATTEMPT ?= docs/performance/experiments/mac16-work-live/attempts/20261219T023153Z-b909aebe
.PHONY: perf-work-history-lint
perf-work-history-lint:
	uv run --locked python scripts/check_work_live.py "$(WORK_HISTORY_ATTEMPT)"

.PHONY: perf-tool-accuracy-lint
perf-tool-accuracy-lint:
	uv run --locked python scripts/check_tool_accuracy.py "$(TOOL_ATTEMPT)"


# Each combined source record includes preconditioning, latency and both BFCL cohorts.
MAC16_STUDIES = docs/performance/experiments
MAC16_PROFILE ?= $(MAC16_STUDIES)/mac16-mma-profile/attempts/20261219T183729Z-99737f60
MAC16_ARGS = --combined $(foreach attempt,$(MAC16_PROFILE),"$(attempt)")
# Preserve explicit overrides for replaying historical split ledgers.
ifneq ($(strip $(MAC16_QUALITY) $(MAC16_FIRST) $(MAC16_REPEAT)),)
MAC16_QUALITY ?= $(MAC16_STUDIES)/mac16-serial-actions/attempts/20261219T124949Z-368d2a5a
MAC16_FIRST ?= $(MAC16_STUDIES)/mac16-delta-2048/attempts/20261219T132725Z-b339982d
MAC16_REPEAT ?= $(MAC16_STUDIES)/mac16-delta-paired/attempts/20261219T133946Z-6dbf3e1d
MAC16_ARGS = "$(MAC16_QUALITY)" "$(MAC16_FIRST)" "$(MAC16_REPEAT)"
endif
MAC16_CHECK = uv run --locked python scripts/check_mac16_targets.py $(MAC16_ARGS)
.PHONY: perf-mac16-replay perf-mac16-target-lint
perf-mac16-replay:
	$(MAC16_CHECK)

perf-mac16-target-lint:
	$(MAC16_CHECK) --strict

MAC16_SHORT ?= $(MAC16_STUDIES)/mac16-short-admission/attempts/20261219T195514Z-71fa3ce4
.PHONY: perf-mac16-short-lint
perf-mac16-short-lint:
	uv run --locked python scripts/qualify_mac16_short.py "$(MAC16_SHORT)"

# Grade near-window use independently of daily release usability checks.
.PHONY: perf-32k-lint perf-32k-local perf-32k-branch-lint perf-32k-cold-lint perf-32k-restore-lint perf-32k-replay-lint perf-32k-physical
AGENT_32K_EVIDENCE ?= docs/performance/experiments/qwen-iq2-spacing-matrix/attempts/20261217T202230Z-572d3099/cases.json
perf-32k-lint:
	uv run --locked python scripts/check_agent_32k.py "$(AGENT_32K_EVIDENCE)"

BRANCH_32K_ATTEMPT ?= docs/performance/experiments/qwen-32k-branch/attempts/20261217T154000Z-5b8e4054
perf-32k-branch-lint:
	uv run --locked python scripts/check_32k_branch.py "$(BRANCH_32K_ATTEMPT)"

perf-32k-cold-lint:
	uv run --locked python scripts/check_32k_cold.py

perf-32k-restore-lint:
	uv run --locked python scripts/check_32k_restore.py

perf-32k-replay-lint:
	uv run --locked python scripts/check_32k_replay.py

# Grade the frozen Metal studies on any host without running inference.
.PHONY: perf-thin-lint
perf-thin-lint:
	uv run --locked pytest -q tests/test_thin_metal.py

.PHONY: perf-32k-physical-lint
perf-32k-physical-lint:
	@test -n "$(PHYSICAL_ATTEMPT)" || { echo "Provide PHYSICAL_ATTEMPT=path/to/reviewed/attempt"; exit 1; }
	uv run --locked python scripts/measure_32k_physical.py --grade "$(PHYSICAL_ATTEMPT)"

perf-32k-physical:
	uv run --locked --extra inference python scripts/measure_32k_physical.py --check-host
	uv run --locked --extra inference python scripts/perf_journal.py run qwen-32k-physical

perf-32k-local:
	@mkdir -p .build/performance
	@ledger=".build/performance/agent-32k-$$(date -u +%Y%m%dT%H%M%SZ).json"; \
	echo "Recording $$ledger"; \
	uv run --locked --extra inference python scripts/measure_agent_32k.py --this-mac "$$ledger" && \
	uv run --locked --extra inference python scripts/check_agent_32k.py --local "$$ledger"

# The additional 40 percent target uses EvonInfer as both the incumbent and challenger.
UPLIFT_EVIDENCE ?= docs/performance/experiments/m2max-verified-argument-block/attempts/20261210T194555Z-fa8f00e9/cases.json
UPLIFT_QUALITY ?= docs/performance/experiments/m2max-argument-workloads/attempts/20261210T202405Z-4dd6689d/cases.json
perf-uplift-lint:
	uv run --locked python scripts/check_m2_uplift.py "$(UPLIFT_EVIDENCE)" --quality "$(UPLIFT_QUALITY)" $(if $(UPLIFT_REPEAT),--repeat "$(UPLIFT_REPEAT)")

perf-state-lint:
	uv run --locked python scripts/check_m2_gate_state.py $(if $(STATE_EVIDENCE),"$(STATE_EVIDENCE)") $(if $(STATE_WORKER),--worker "$(STATE_WORKER)") $(if $(STATE_BUNDLE),--bundle "$(STATE_BUNDLE)")

SHORT_STATE_EVIDENCE ?= docs/performance/experiments/m2max-bounded-short-state/attempts/20261210T235900Z-6244c2f5/cases.json
TOOL_STATE_EVIDENCE ?= docs/performance/experiments/m2max-bounded-tool-readback/attempts/20261211T000241Z-0584859c/cases.json
perf-short-state-lint:
	uv run --locked python scripts/check_m2_short_state.py "$(SHORT_STATE_EVIDENCE)" $(if $(SHORT_STATE_WORKER),--worker "$(SHORT_STATE_WORKER)") $(if $(SHORT_STATE_BUNDLE),--bundle "$(SHORT_STATE_BUNDLE)")
	uv run --locked python scripts/check_m2_tool_trajectory.py "$(TOOL_STATE_EVIDENCE)" --state "$(SHORT_STATE_EVIDENCE)"

.PHONY: perf-prefill-16
perf-prefill-16:
	uv run --locked python scripts/check_paged_prefill.py --measure-physical-16

perf-journal-lint:
	$(PYTHON) scripts/perf_journal.py check

perf-agent-lint:
	uv run --locked python scripts/performance_lint.py --evidence "$(PERF_EVIDENCE)"

perf-workload-lint:
	uv run --locked python scripts/workload_lint.py --timing "$(PERF_EVIDENCE)" --evidence "$(QUALITY_EVIDENCE)"

perf-measure-workloads:
	uv run --locked --extra inference python scripts/workload_lint.py --measure --bundle "$(M2MAX_BUNDLE)" --bfcl-checkout "$(BFCL_CHECKOUT)" --timing "$(PERF_OUTPUT)" --evidence "$(QUALITY_OUTPUT)"

perf-measure:
	uv run --locked --extra inference python scripts/compare_local.py --performance-gate --stock-checkout "$(STOCK_CHECKOUT)" --stock-binary "$(STOCK_BINARY)" $(if $(M2MAX_BUNDLE),--qwen4-m2max-bundle "$(M2MAX_BUNDLE)") --output "$(PERF_OUTPUT)"

site-figures:
	uv run --no-project --python 3.12 --with matplotlib==3.10.8 python scripts/render_site_figures.py

site-render:
	uv run --locked python scripts/site_evidence.py --write

release-lint: site-lint
	uv run --locked python scripts/release_surfaces.py

site-lint:
	uv run --locked python scripts/export_mac_matrix.py
	uv run --locked python scripts/site_evidence.py
	uv run --locked pytest -q tests/test_site_evidence.py tests/test_site_editorial.py tests/test_update_highlights.py tests/test_website.py tests/test_perf_journal.py -m 'not browser'

.PHONY: structured-lint
structured-lint:
	uv run --locked pytest -q tests/test_structured.py tests/test_json_output.py tests/test_format_repair.py \
		tests/test_mac16_receipts.py tests/test_mac16_nested.py tests/test_mac16_catalog.py \
		tests/test_mac16_split.py tests/test_split_tool_protocol.py \
		tests/test_guarded_recovery.py tests/test_guarded_exit.py tests/test_result_binding.py \
		tests/test_registered_read.py tests/test_scoped_reads.py tests/test_guarded_applicability.py \
		tests/test_guarded_results.py

lint: site-lint structured-lint
	uv run --locked ruff check
	uv run --locked ruff format --check
	cargo fmt --check --manifest-path native/fusion/Cargo.toml
	cargo fmt --check --manifest-path desktop/src-tauri/Cargo.toml

studio:
	uv run --locked --extra bot evoninfer console

desktop:
	uv run --locked --group desktop python scripts/build_desktop.py

desktop-toolbar-test:
	mkdir -p .build
	xcrun clang -fobjc-arc -mmacosx-version-min=13.0 -framework AppKit -framework WebKit desktop/src-tauri/src/workspace_toolbar.m desktop/tests/workspace_toolbar.m -o .build/toolbar-test
	.build/toolbar-test
	xcrun clang -fobjc-arc -mmacosx-version-min=13.0 -framework AppKit -framework WebKit -framework UserNotifications desktop/tests/server_menu.m -o .build/server-menu-test
	.build/server-menu-test
	xcrun clang -fobjc-arc -mmacosx-version-min=15.0 -framework AppKit desktop/tests/update_highlights.m -o .build/update-highlights-test
	.build/update-highlights-test

engine-package: native
	$(PYTHON) scripts/package_engine.py

reports:
	uv run --script scripts/render_reports.py

verify:
	uv run --locked python scripts/check_release.py

# Fail on per-request drift, even when a pooled mean looks acceptable.
FROZEN_MMA_RUNS ?= $(wildcard $(MAC16_STUDIES)/mac16-frozen-mma/attempts/*) $(wildcard $(MAC16_STUDIES)/mac16-core-mma/attempts/*)
.PHONY: perf-frozen-mma-replay perf-frozen-mma-lint
perf-frozen-mma-replay:
	uv run --locked python scripts/qualify_frozen_mma.py $(FROZEN_MMA_RUNS)

perf-frozen-mma-lint:
	uv run --locked python scripts/qualify_frozen_mma.py $(FROZEN_MMA_RUNS) --strict

# Replay diagnostic evidence only. This cannot approve an installer.
.PHONY: perf-frozen-diagnostics-lint
perf-frozen-diagnostics-lint:
	uv run --locked pytest -q tests/test_mma_oracle.py tests/test_steady_mma_report.py \
		tests/test_mma_match.py tests/test_mma_ranges.py tests/test_mma_locality.py tests/test_mma_timeline.py \
		tests/test_mac16_spans.py tests/test_mac16_delta.py tests/test_frozen_mma.py tests/test_prefix_store.py tests/test_metal_route.py tests/test_adaptive_endurance.py tests/test_adaptive_exit.py \
		tests/test_adaptive_prefix_transition.py tests/test_guarded_pressure.py tests/test_guarded_cancel.py tests/test_guarded_active.py \
		tests/test_frozen_pack.py tests/test_frozen_import.py tests/test_frozen_reader.py tests/test_perf_cores.py tests/test_operand_audit.py tests/test_operand_contract.py

.PHONY: perf-adaptive-release-lint
perf-adaptive-release-lint:
	uv run --locked python scripts/qualify_adaptive_service.py $(MAC16_STUDIES)/mac16-adaptive-release44/attempts/*
