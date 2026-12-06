.PHONY: install lint test test-fast check-defaults banner

install:
	uv pip install -e ".[dev]"

lint:
	uv run ruff check nutmeg scripts tests examples

test:
	uv run pytest

test-fast:
	uv run pytest -m "not slow"

check-defaults:
	uv run nutmeg --no-banner check-defaults m2-train --tier exact
	uv run nutmeg --no-banner check-defaults uq eval --print-profile >/dev/null

banner:
	uv run nutmeg banner --style full
