# Contributing to NUTMEG

Thank you for your interest in contributing to **NUTMEG**.

## Issues, Discussions & Pull Requests

- **Questions & physics discussions:** Use [GitHub Discussions](https://github.com/NUTMEG-Generator/nutmeg/discussions) for usage questions, analysis workflows, experimental comparisons, and general physics discussion.
- **Bug reports & feature requests:** Use the [GitHub Issues](https://github.com/NUTMEG-Generator/nutmeg/issues) templates and include `nutmeg --version`, checkpoint / Hugging Face revision, OS and CPU/GPU architecture, and a minimal reproducer.
- **Pull requests & upstream sync:** Bug-fix and documentation PRs are welcome! Note that public releases on `NUTMEG-Generator/nutmeg` are synced from an upstream development repository, so maintainer-reviewed PRs may occasionally be integrated via a synced release commit (with author attribution preserved) rather than merged directly through the GitHub merge button. For larger features or architectural changes, please open an Issue or Discussion first to align on design.

## Development Setup

```bash
git clone https://github.com/NUTMEG-Generator/nutmeg.git
cd nutmeg
uv venv --python 3.12
uv pip install -e ".[dev]"
```

## Running Checks

Before opening a pull request, verify linting, type checking, wheel isolation, and the fast unit test suite:

```bash
uv run ruff check nutmeg tests examples
uv run pyright
uv run pytest -m "not slow"
make test-wheel
```

## Guidelines

- **Exact conservation:** Changes to event composition, kinematics, or sampling must preserve exact four-momentum and quantum-number conservation (`max|ΔP_lab|` at float64 machine precision).
- **EMA weights:** Validation, generation, and checkpoint selection default to exponential moving average (EMA) weights.
- **Wheel self-containment:** Package resources must resolve via `importlib.resources` rather than assuming a source Git checkout.
- **No large binary artifacts in Git:** Do not commit HDF5 banks, `.pt` checkpoints, or rendered PDFs. Released checkpoints belong on [Hugging Face Hub](https://huggingface.co/NUTMEG-Generator).
- **Documentation & tests:** Update relevant files in `docs/` and add unit tests in `tests/` for any user-visible API, CLI, data contract, model, or UQ change.
