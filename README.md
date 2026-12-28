# Zero-FSQ

Zero-FSQ (ZFSQ) is a training-free scalar quantizer for audio language models.
It maps each channel of an audio codec’s continuous output to a discrete index
using a calibrated scale and a softsign transform. The quantizer needs no learned codebook.

**Status** — The PyTorch package supports pink-noise calibration, encoding and
decoding. The [VibeVoice workflow](docs/experiments.md#calibrate-and-check-vibevoice)
includes the pinned codec, reusable scales and streaming checks.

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

The core package requires only PyTorch. The [package testing guide](docs/package_testing.md)
explains how to verify the wheel in isolation. The [experiment guide](docs/experiments.md)
covers the pinned models, stack checks and run records. Experiment outputs and
acceptance artifacts stay in the checkout's Git-ignored `runs/` directory.

## Basic use

```python
import torch
from zero_fsq import ZeroFSQ

quantizer = ZeroFSQ(num_channels=4)
frame = torch.tensor([[0.0, 1.0, 3.0, 4.0]])
indices = quantizer.encode(frame)  # [[12, 20, 24, 24]]
restored = quantizer.decode(indices)  # [[0.0, 1.0, 3.0, 3.0]]
```

This example uses unit scales. For codec latents, call
`quantizer.calibrate_from_pink_noise(model, seed=0)` once with an eval-mode
codec and the matching channel count. The model must expose `device`, `dtype`
and `encode(waveform, sample=False).latents`. The FP32 scales travel with the
PyTorch state dict. For the experiments, use the saved VibeVoice calibration
linked above.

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
