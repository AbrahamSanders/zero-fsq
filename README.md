# Zero-FSQ

Zero-FSQ (ZFSQ) is a training-free scalar quantizer for audio language models.
It maps each channel of an audio codec’s continuous output to a discrete index
using a calibrated scale and a softsign transform. The quantizer needs no learned codebook.

**Status** — The PyTorch package, pinned experiment stack and run records are available.
The public `ZeroFSQ` class supports encoding and decoding with supplied scales.
Codec calibration and streaming validation are planned for S02.

The [specification](docs/specs/zfsq_training_free_sq_spec.md) describes the method
and planned experiments. The [implementation plan](docs/plans/zfsq_implementation_plan.md)
tracks progress and explains the repository layout.

## Installation

The package supports Python 3.11+. In your preferred Python environment, install
the package as follows, optionally including development dependencies:

```bash
# Quantizer only
python -m pip install -e .

# Experiments and their tests
python -m pip install -e '.[experiments,dev]'

# Development install (used by CI)
python -m pip install -e '.[dev]'
```

The core package requires only PyTorch. The [experiment guide](docs/experiments.md)
explains how to check the pinned models, inspect a wheel and resume from a run record.

## Basic use

```python
import torch
from zero_fsq import ZeroFSQ

quantizer = ZeroFSQ(num_channels=4)
frame = torch.tensor([[0.0, 1.0, 3.0, 4.0]])
indices = quantizer.encode(frame)  # [[12, 20, 24, 24]]
restored = quantizer.decode(indices)  # [[0.0, 1.0, 3.0, 3.0]]
```

This example uses unit scales. For codec latents, copy the calibrated per-channel
scales into `quantizer.scales` before encoding. The scales travel with the PyTorch
state dict.

## Development

Run the checks in this environment:

```bash
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

The `dev` extra installs pytest and Ruff. Default tests run offline on CPU.
CI runs the same checks on Python 3.11 and 3.14.

[MIT license](LICENSE).
