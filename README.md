# Zero-FSQ

Zero-FSQ (ZFSQ) is a training-free scalar quantizer for audio language models.
It maps each channel of an audio codec’s continuous output to a discrete index
using a calibrated scale and a softsign transform. The quantizer needs no learned codebook.

**Status** — Design complete. Implementation has not started.

The [specification](docs/specs/zfsq_training_free_sq_spec.md) describes the method
and planned experiments. The [implementation plan](docs/plans/zfsq_implementation_plan.md)
tracks progress and explains the repository layout.

## Installation

The package supports Python 3.11+. In your preferred Python environment, install
the package as follows, optionally including development dependencies:

```bash
# Quantizer only
python -m pip install -e .

# Experiments (planned, currently adds no dependencies)
python -m pip install -e '.[experiments]'

# Development install (used by CI)
python -m pip install -e '.[dev]'
```

## Development

Run the checks in this environment:

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

Direct runtime dependencies can be found in `pyproject.toml`.
The `dev` extra installs pytest & Ruff. Tests run offline.
CI runs the same checks on Python 3.11 and 3.14.

[MIT license](LICENSE).
