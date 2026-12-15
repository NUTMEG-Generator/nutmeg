.PHONY: install lint typecheck test test-fast test-wheel test-internal export-check check-defaults banner

install:
	uv pip install -e ".[dev]"

lint:
	uv run --no-sync ruff check nutmeg tests examples

typecheck:
	uv run --no-sync pyright

test:
	uv run --no-sync pytest

test-fast:
	uv run --no-sync pytest -m "not slow"

test-wheel:
	@set -eu; \
	TMP_DIR="$$(mktemp -d /tmp/nutmeg-wheel-test.XXXXXX)"; \
	trap 'rm -rf "$$TMP_DIR"' EXIT; \
	BASE_PY="$$(uv run --no-sync python -c 'import sys; print(sys.executable)')"; \
	BASE_SP="$$(uv run --no-sync python -c 'import site; print(site.getsitepackages()[0])')"; \
	uv build --wheel --out-dir "$$TMP_DIR/dist"; \
	WHEEL="$$(ls "$$TMP_DIR"/dist/nutmeg_generator-*.whl)"; \
	uv venv --python "$$BASE_PY" "$$TMP_DIR/venv"; \
	uv pip install --python "$$TMP_DIR/venv/bin/python" --no-deps --force-reinstall "$$WHEEL"; \
	WHEEL_SP="$$("$$TMP_DIR/venv/bin/python" -c 'import site; print(site.getsitepackages()[0])')"; \
	printf '%s\n' "$$BASE_SP" > "$$WHEEL_SP/_host_deps.pth"; \
	(cd "$$TMP_DIR" && \
		TMP_DIR="$$TMP_DIR" "$$TMP_DIR/venv/bin/python" -c "import os; from pathlib import Path; import nutmeg, nutmeg.configs; assert Path(nutmeg.__file__).resolve().is_relative_to(Path(os.environ['TMP_DIR']).resolve()), nutmeg.__file__; assert len(nutmeg.configs.list_profiles()) == 5; print('isolated wheel ok:', nutmeg.__file__)" && \
		"$$TMP_DIR/venv/bin/nutmeg" --no-banner info --json >/dev/null && \
		"$$TMP_DIR/venv/bin/nutmeg" --no-banner models --offline --json >/dev/null && \
		"$$TMP_DIR/venv/bin/nutmeg" --no-banner check-defaults m2-train --tier exact >/dev/null && \
		"$$TMP_DIR/venv/bin/nutmeg" --no-banner check-defaults uq eval --print-profile >/dev/null && \
		"$$TMP_DIR/venv/bin/nutmeg" build-shards --help >/dev/null && \
		"$$TMP_DIR/venv/bin/nutmeg" uq --help >/dev/null && \
		"$$TMP_DIR/venv/bin/nutmeg" h5-contract --help >/dev/null)

test-internal:
	@if [ -d private/tests ]; then \
		uv run --no-sync pytest tests private/tests; \
	else \
		uv run --no-sync pytest tests; \
	fi

export-check:
	@if [ -f private/release/export_public.py ]; then \
		uv run --no-sync python private/release/export_public.py --check; \
	else \
		echo "export-check: public export manifest only exists in internal repository."; \
	fi

check-defaults:
	uv run --no-sync nutmeg --no-banner check-defaults m2-train --tier exact
	uv run --no-sync nutmeg --no-banner check-defaults uq eval --print-profile >/dev/null

banner:
	uv run --no-sync nutmeg banner --style full
