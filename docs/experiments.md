# Experiment setup and run records

Run these commands at the checkout root with Python 3.11 or newer. The
[`experiments` extra](../scripts/requirements.txt) pins the shared stack.
The [development extra](../scripts/requirements-dev.txt) supplies pytest and Ruff.
Both come from the same files on Local and EmpireAI Beta.

## Check the experiment stack

```bash
python -m pip install -e '.[experiments,dev]'
python -m pip check
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4
root="$HOME/zfsq-runs/s01"
python -m scripts.check_stack --output-dir "$root/verified"
```

The first run downloads the public 0.6B Base weights and tokenizer to the
Hugging Face cache (about 1.2 GB). Allow another 2.5 GB for the temporary
FP32 copy. Keep both the cache and output directory outside the checkout.
The check saves and reloads both components locally, verifies the fast
vocabulary, token IDs and decoded text, and requires identical finite logits.
It writes `$root/verified/run.json` and removes the temporary copy.

The same command constructs VibeVoice, Cohere ASR v2 and Nemotron 3
Diarization through the Transformers auto classes on PyTorch's `meta` device.
This verifies class dispatch without downloading those weights or scoring audio.
The [snapshot list and loader](../scripts/stack.py) pair each Qwen3 Base model
with the tokenizer from the same commit. Use `load_qwen()` for development
and `load_qwen(MAIN)` for the main comparison. Keep the Transformers release
and its [source commit](https://github.com/huggingface/transformers/commit/7c10499824af65dad91c0f7e0122ab6282d5994c)
together when updating the pins.

With the snapshot cached, repeat the check offline and run both test groups.

```bash
export HF_HUB_OFFLINE=1
python -m scripts.check_stack --local-files-only --output-dir "$root/verified"
python -m pytest
python -m pytest -m integration
```

The default tests use synthetic inputs. The opt-in tests use the cached 0.6B
snapshot and exercise Datasets and Trainer state persistence.

## Use a run record

Use [`RunInputs`](../scripts/records.py) to capture resolved settings, named seeds,
data fingerprints, model repositories and revisions, precision and software.
Use `experiment_versions()` to check the installed versions against the pins.
For Hub datasets include the revision and the processed dataset's
`_fingerprint`. For local inputs include a fingerprint of the versioned data
manifest. Keep raw recordings, transcripts, participant identifiers and
credentials out of records.

Assign `recording_id(source_id, stream)` once per independent recording.
Use a stable pseudonymous source ID and a distinct stream key for each
mixture, enrollment or generation. Reuse the ID across chunks and intervening
text. Start a fresh codec cache when the recording changes.

One writer calls `save_run` with the output directory, inputs, hardware, state
and full metric history. For Trainer jobs, store the relative checkpoint path
in `state` and pass `trainer.state.log_history` as `history`. The checkpoint
retains the actual model, optimizer and RNG state. For shard jobs, record the
next shard after its predecessor is durable.

Call `load_run(output_dir, inputs)` before reusing any output. It checks the
saved inputs and cache key against the current inputs. A mismatch raises
`ValueError` on read or update. Use a new directory when inputs change.
Moving a run or updating progress leaves its key unchanged. See the
[resume tests](../scripts/tests/test_records.py) for examples.

## Inspect the core wheel in isolation

The following Linux check installs CPU PyTorch and the wheel into a fresh
directory. Python's `-IS` flags isolate the check from the editable install,
checkout and environment packages.

```bash
root="$HOME/zfsq-runs/s01"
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
PY
```

Expect only `zero_fsq/` and distribution metadata in the wheel. PyTorch is
the only unconditional dependency. The other requirements carry extra markers.
