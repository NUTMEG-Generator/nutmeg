# Contributing to NUTMEG

Thank you for your interest in contributing to **NUTMEG**.

## Development Setup

```bash
git clone https://github.com/NUTMEG-Generator/nutmeg.git
cd nutmeg
uv venv --python 3.12
uv pip install -e ".[dev]"
```

## Running Checks

Before opening a pull request, verify linting and the unit test suite:

```bash
uv run ruff check nutmeg scripts tests examples
uv run pytest -m "not slow"
```

## Guidelines

- **Exact conservation:** Changes to event composition, kinematics, or sampling must preserve exact four-momentum and quantum-number conservation (`max|ΔP_lab|` at float64 machine precision).
- **EMA weights:** Validation, generation, and checkpoint selection default to exponential moving average (EMA) weights.
- **No large binary artifacts in Git:** Do not commit HDF5 banks, `.pt` checkpoints, or rendered PDFs. Released checkpoints belong on [Hugging Face Hub](https://huggingface.co/NUTMEG-Generator).
- **Documentation & tests:** Update relevant files in `docs/` and add unit tests in `tests/` for any user-visible CLI, data contract, model, or UQ change.
