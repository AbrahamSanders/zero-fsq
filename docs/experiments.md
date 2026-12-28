# Experiment setup and run records

Run these commands at the checkout root with Python 3.11 or newer. The
[`experiments` extra](../scripts/requirements.txt) pins the shared stack.
The [development extra](../scripts/requirements-dev.txt) supplies pytest and Ruff.
Use both on Local and EmpireAI Beta.

```bash
python -m pip install -e '.[experiments,dev]'
python -m pip check
```

The [snapshot list and loader](../scripts/stack.py) pair each Qwen3 Base model
with the tokenizer from the same commit. Use `load_qwen()` for development
and `load_qwen(MAIN)` for the main comparison. Keep the Transformers release
and its [source commit](https://github.com/huggingface/transformers/commit/7c10499824af65dad91c0f7e0122ab6282d5994c)
together when updating the pins.

## Check the experiment stack

External dependencies use their libraries' native caches. The Qwen loader
respects the environment's Hugging Face cache settings, including the
default `HF_HOME`. All runs can reuse the same pinned snapshot.

On Local, download the 0.6B Base model and fast tokenizer (about 1.2 GB)
once if the pinned revision is missing from the Hub cache.

```bash
CUDA_VISIBLE_DEVICES="" python -c "from scripts.stack import load_qwen; load_qwen()"
```

Run the same offline CPU checks on Local or inside an EmpireAI Beta
`beta_test` job. On Beta, first stage the pinned snapshot in the Hub cache
used by the job. Preserve its relative links and target files during transfer.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
    python -m pytest -m integration scripts/tests/test_stack.py -v
```

The [stack tests](../scripts/tests/test_stack.py) check installed versions and
construct VibeVoice, Cohere ASR v2 and Nemotron 3 Diarization on PyTorch's
`meta` device without loading their weights. The Qwen test exports the model
and tokenizer, reloads them locally and requires matching vocabulary,
token IDs, decoded text and finite, identical FP32 logits. Allow 2.5 GB for
the temporary export under `runs/`. Pytest removes it after the test.

To save a test report, append `--junitxml=runs/s01/stack.xml` to the pytest
command. Stack checks do not create experiment records. Run
`python -m pytest -m integration` to include Datasets, Trainer state
persistence and the [VibeVoice checks](#calibrate-and-check-vibevoice).
Cache both pinned models first. GPU and distributed checks are covered in
[S16](plans/zfsq_implementation_plan.md#s16-qualify-distributed-training-and-inference).

## Calibrate and check VibeVoice

Create the shared M1 calibration on CPU from the pinned
[`microsoft/VibeVoice-AcousticTokenizer`](../scripts/stack.py). The first run
downloads the weights into the native Hub cache. Add `--offline` when the
snapshot is already available.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 \
    python -m scripts.calibrate runs/s02/calibration --seed 0
```

The [calibration script](../scripts/calibrate.py) passes one 30 s probe to
the frozen encoder with sampling disabled. The 720,000 samples yield
225 frames. [Section 2](specs/zfsq_training_free_sq_spec.md#2-quantizer-implementation-specification)
defines the filter, standard deviation and per-channel quantile.
The [run record](#use-a-run-record) stores the seed, codec revision, FP32
precision, grid settings, SHA-256 of the probe bytes and 64 FP32 scales.
Use `state.fingerprint` to identify this exact calibration in downstream
caches. Repeating the command validates and reuses the record. Use a new
directory for a different seed or codec revision.

Load the same record on every shard or rank, including for ordinal loss and
export. The loader checks the pinned stack and requires no codec weights.

```python
from pathlib import Path
from scripts.calibrate import load_calibration

quantizer = load_calibration(Path("runs/s02/calibration"), seed=0)
```

The [codec adapter](../scripts/codec.py) accepts 24 kHz mono floating-point
audio shaped `[B, 1, samples]`. Each hop of 3,200 samples produces one frame
at 7.5 Hz. The native layout is `[B, frames, 64]` even for 64 frames.
For a whole recording, call `codec.encode(audio)` without a stream.
For chunks, allocate a fresh `CodecStream` for each recording and keep it
across calls, including any intervening text. All chunks except the last
must contain whole hops. This example uses the quantizer above and a
synthetic clip with one complete hop and one partial hop.

```python
import torch
from scripts.codec import CodecStream, load_codec
from scripts.records import recording_id

codec = load_codec(local_files_only=True)
stream = CodecStream(recording_id("fixture", "mix"))
audio = torch.randn(1, 1, 5000, generator=torch.Generator().manual_seed(42)) * 0.08
first_chunk, last_chunk = audio.split([3200, 1800], dim=-1)
first = codec.encode(first_chunk, stream=stream)
last = codec.encode(last_chunk, stream=stream, final=True)
valid_samples = first.valid_samples + last.valid_samples
latents = torch.cat([first.latents, last.latents], dim=1)
indices = quantizer.encode(latents)
frames = quantizer.decode(indices)
blocks = [codec.decode(frame, stream=stream) for frame in frames.split(1, dim=1)]
waveform = torch.cat(blocks, dim=-1)
restored = waveform[..., :valid_samples]
assert restored.shape == audio.shape
```

The encoder and decoder keep separate caches. Remove final right padding
once after concatenation. For generated frames, keep all decoded samples.

Run the [offline comparison](../scripts/tests/test_vibevoice.py) with the
cached weights. It creates a temporary calibration, checks both continuous
and quantized playback and logs first, last and maximum errors. See the
[S02 record](plans/zfsq_implementation_plan.md#s02-validate-vibevoice-and-the-reference-zfsq)
for tolerances and results.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 \
    python -m pytest -m integration scripts/tests/test_vibevoice.py -v \
    -o junit_logging=all -rP --junitxml=runs/s02/streaming.xml
```

## Use a run record

A run executes an experiment with specific inputs and settings. Give it
a directory under the checkout's Git-ignored `runs/`, such as
`runs/s03/pink-probe/`. Keep its `run.json`, metrics, checkpoints and
outputs together. Use `runs/cache/` for project-generated data shared across
runs, such as precomputed codec features.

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
