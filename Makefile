PYTHON ?= python3

.PHONY: setup fusion native native-test test lint studio desktop engine-package reports verify
setup:
	uv sync --locked --extra inference

native:
	$(PYTHON) scripts/build_native.py

native-test:
	$(PYTHON) scripts/build_native.py --test

fusion:
	cargo build --locked --release --manifest-path native/fusion/Cargo.toml --target-dir .build/fusion

test: fusion
	uv run --locked pytest -m 'not browser'
	uv run --locked evoninfer selftest

lint:
	uv run --locked ruff check
	uv run --locked ruff format --check
	cargo fmt --check --manifest-path native/fusion/Cargo.toml
	cargo fmt --check --manifest-path desktop/src-tauri/Cargo.toml

studio:
	uv run --locked evoninfer console

desktop:
	uv run --locked --group desktop python scripts/build_desktop.py

engine-package: native
	$(PYTHON) scripts/package_engine.py

reports:
	uv run --script scripts/render_reports.py

verify:
	uv run --locked python scripts/check_release.py
