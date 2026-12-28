# Testing the Zero-FSQ package

From the checkout root, install the development dependencies and run the
package tests on CPU with Python 3.11 or newer.

```bash
python -m pip install -e '.[dev]'
python -m pytest tests
```

For model compatibility checks, see the [experiment guide](experiments.md).

## Inspect the core wheel in isolation

The following Linux check installs CPU PyTorch and the wheel into a fresh
directory. Python's `-IS` flags isolate the check from the editable install,
checkout and environment packages.

```bash
root="$PWD/runs/s02"
mkdir -p "$root"
work=$(mktemp -d "$root/wheel-XXXXXXXX")
python -m pip wheel --no-deps -w "$work" .
unzip -l "$work"/zero_fsq-*.whl
unzip -p "$work"/zero_fsq-*.whl '*.dist-info/METADATA' | grep -E '^(Requires-|Provides-)'
python -m pip install --target "$work/core" --index-url https://download.pytorch.org/whl/cpu \
    'torch==2.16.0' "$work"/zero_fsq-*.whl
python -IS - "$work/core" <<'PY'
import importlib.util
import pathlib
import sys

sys.path.insert(0, sys.argv[1])
import torch
import zero_fsq
from zero_fsq import ZeroFSQ

assert pathlib.Path(zero_fsq.__file__).is_relative_to(sys.argv[1])
assert all(importlib.util.find_spec(p) is None for p in ("transformers", "scripts", "datasets", "accelerate"))
q = ZeroFSQ(num_channels=4)
x = torch.tensor([[0., 1., 3., 4.]])
codes = q.encode(x)
restored = q.decode(codes)
assert codes.tolist() == [[12, 20, 24, 24]]
assert restored.tolist() == [[0., 1., 3., 3.]]

directory = pathlib.Path(sys.argv[1]).parent / "checkpoint"
q.scales.copy_(torch.tensor([0.5, 1., 2., 3.]))
q.save_pretrained(directory)
loaded = ZeroFSQ.from_pretrained(directory)
assert loaded.config == q.config
assert torch.equal(loaded.scales, q.scales)
assert torch.equal(loaded.encode(x), q.encode(x))
PY
```

Expect only `zero_fsq/` and distribution metadata in the wheel. PyTorch is
the only unconditional dependency. The other requirements carry extra markers.
The checkpoint round trip uses the two local quantizer files without a codec,
seed or experiment record.
