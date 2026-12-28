# Experiment setup and run records

Run these commands at the checkout root with Python 3.11 or newer. The
[`experiments` extra](../scripts/requirements.txt) pins the shared stack.
The [development extra](../scripts/requirements-dev.txt) supplies pytest, Ruff
and NumPy for the adapter tests.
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

If the 0.6B Base model and fast tokenizer are missing from the Hub cache,
use `hf download` on Local with the repository ID and `--revision` from the
[0.6B checkpoint](../scripts/stack.py) (about 1.2 GB).

Run the same offline CPU checks on Local or inside an EmpireAI Beta
`beta_test` job. On Beta, first stage the pinned snapshot in the Hub cache
used by the job. Preserve its relative links and target files during transfer.

```bash
HF_HUB_OFFLINE=1 python -m pytest -m integration scripts/tests/test_stack.py -v
```

The [stack tests](../scripts/tests/test_stack.py) check installed versions and
construct VibeVoice, Cohere ASR v2 and Nemotron 3 Diarization on PyTorch's
`meta` device without loading their weights. The Qwen test exports the model
and tokenizer, reloads them locally and requires matching vocabulary,
token IDs, decoded text and finite, identical FP32 logits. Allow 2.5 GB for
the temporary export under `runs/`. Pytest removes it after the test.

Stack checks do not create experiment records. Run
`python -m pytest -m integration` to include Datasets, Trainer state
persistence and the [VibeVoice checks](#calibrate-and-check-vibevoice).
Cache both pinned models first. GPU and distributed checks are covered in
[S16](plans/zfsq_implementation_plan.md#s16-qualify-distributed-training-and-inference).

## Calibrate and check VibeVoice

Run the [calibration script](../scripts/calibrate.py) on CPU to create the
shared M1 calibration from the pinned
[`microsoft/VibeVoice-AcousticTokenizer`](../scripts/stack.py). The first run
downloads the weights and matching feature extractor into the native Hub cache.
Set `HF_HUB_OFFLINE=1` to require cached files.

```bash
python -m scripts.calibrate runs/s02/review --seed 0
```

Each invocation makes one fresh pass through the frozen encoder with
`sample=False`. The 30 s probe goes directly to `codec.model` to preserve
its standard deviation of 0.08.
Its 720,000 samples already fill 225 complete hops.
[Section 2](specs/zfsq_training_free_sq_spec.md#2-quantizer-implementation-specification)
defines the filter and per-channel quantile. Use a new output directory if
the seed, codec revision or other run inputs change.

The output directory contains three files.

| File | Contents |
| --- | --- |
| `quantizer_config.json` | Channel count, level count and softsign limit α |
| `quantizer.pt` | PyTorch state dict with the 64 FP32 scales |
| `run.json` | [Run record](#use-a-run-record) with the seed, probe SHA-256, codec revision, precision and software. `state.artifacts` maps relative filenames to SHA-256 checksums. |

Use `state.fingerprint` to identify the calibration in downstream caches.
Only the two quantizer files are needed to load the calibration. See the
[README](../README.md#basic-use) for package usage.

With the model cached, run the [VibeVoice integration tests](../scripts/tests/test_vibevoice.py)
to check complete recordings, streaming, scale reload and playback.

```bash
HF_HUB_OFFLINE=1 python -m pytest -m integration scripts/tests/test_vibevoice.py -v -rP
```

The [codec adapter](../scripts/codec.py) uses the feature extractor's own
normalization and padding for each recording or live chunk. To isolate the
encoder cache, the streaming test compares against one uncached pass over
the same independently normalized chunks joined together. See the
[S02 record](plans/zfsq_implementation_plan.md#s02-validate-vibevoice-and-the-reference-zfsq)
for the reference, tolerance and result of each comparison.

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
