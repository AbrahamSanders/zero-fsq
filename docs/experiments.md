# Experiment setup and run records

Run these commands at the checkout root with Python 3.11 or newer. The
`experiments` extra installs the [shared stack](../scripts/requirements.txt)
and the [reconstruction dependencies](../scripts/requirements-sweep.txt).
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

## Run the reconstruction sweep

The [sweep](../scripts/sweep.py) implements the
[quantizer validation study](specs/zfsq_training_free_sq_spec.md#quantizer-validation).
First [calibrate VibeVoice](#calibrate-and-check-vibevoice). The default
calibration directory is `runs/s02/review`. Pass `--calibration-dir` to use a
different S02 run. The sweep checks both saved files, the codec revision and
the regenerated probe against the S02 record. It never updates the M1 scales.

For a short CPU check with cached weights, the integration tests generate
synthetic FLACs and exercise shuffling, scoring, interruption and recovery.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 python -m pytest -m integration scripts/tests/test_audioset.py scripts/tests/test_sweep.py
```

For a live check, select an available GPU after inspecting `nvidia-smi`, set
`CUDA_VISIBLE_DEVICES` to its index and run one process. Omit `--device cuda`
to run on CPU. Both commands use seed 0, two VAE draws per clip and batches
of up to 12 reconstructions by default.

```bash
# S03 acceptance pilot with 15 seconds per domain
OMP_NUM_THREADS=4 python -m scripts.sweep runs/s03/pilot --event-pilot --seconds 15 --seed 0 --device cuda

# R01 full study with 10 hours per domain
OMP_NUM_THREADS=4 python -m scripts.sweep runs/r01/study --seconds 36000 --seed 0 --device cuda
```

Use `--levels 3 25 64` in a fresh run directory for a shorter check. The
default covers every integer from 3 to 64. Include 25 in any subset for the
shared operating point. See the [S03 record](plans/zfsq_implementation_plan.md#s03-build-the-reconstruction-sweep)
for measured resource use and the full-run estimate.

### How the sample is frozen

The [sampler](../scripts/audioset.py) uses Hugging Face Datasets with the
default Hub and Datasets caches. It pins the
[AudioSet snapshot](https://huggingface.co/datasets/agkphysics/AudioSet/tree/0c609e8302cf139307f639c57652032af0a88041)
and reads `unbalanced`, split `train`. The full run uses a seeded
[streaming shuffle](https://huggingface.co/docs/datasets/stream#shuffle)
of the shards and a 128-row buffer. This gives a repeatable approximate
shuffle with bounded memory. The ordered manifest records the selected
positions, hashed video IDs, ontology labels, decoded lengths, used lengths,
waveform hashes and exclusion reasons. Streaming inputs use this fingerprint
in place of a materialized Dataset fingerprint.

The v1 mapping expands Speech, Music, and the union of Animal, Natural sounds
and Sounds of things through the snapshot's ontology. It excludes IDs shared
by multiple groups. Every label must map to the same domain. The first
occurrence of each video ID takes precedence. SoundFile decodes the FLAC,
then the sampler averages channels and resamples to 24 kHz with SoXR HQ.
It counts valid samples in shuffled order, trimming only the final clip in
each domain. It logs undecodable, invalid and constant references. Network
errors stop the run so they cannot change the sample silently.

`--event-pilot` limits the candidate pool to a seeded permutation of the
first 800 metadata rows. It restricts the Music branch to isolated wood
block and gong labels. The [viewer](https://huggingface.co/docs/dataset-viewer/rows)
locates individual FLACs by row, checked against the revision, ID and labels.
Datasets downloads just the selected events. This pilot checks ingestion and
cost. Its two percussion clips cannot establish general music quality.
Omit the flag for the ordinary stream, including R01.

### Scores and restart

Give each run its own empty directory under `runs/`. Restart with the
identical command. After the manifest is frozen, `HF_HUB_OFFLINE=1` suffices
with the model cached. A stop during sampling restarts the seeded stream.
Later stops reuse completed latent files and committed score batches.
Use a new directory for different inputs, including CPU thread count,
device, batch size, seed, levels or draw count.

| Artifact | Contents |
| --- | --- |
| `run.json`, `manifest.json` | Resolved inputs, timings, peak memory, fingerprints, mapping, clip order and exclusions |
| `audio/`, `latents/` | Original mono FP32 samples and per-clip tensors, draw seeds and continuous SI-SDR controls |
| `calibration.json` | Per-channel scales, cached tensor checksums, pink draw seeds and probe RMS and scale changes at each amplitude |
| `scores.sqlite` | `scores` keyed by clip, draw, level and condition. Join `scores.condition` to `grids.name` for the source, transform, range and scale hash |
| `scale.csv`, `shape.csv` and corresponding PNGs | Per-domain counts, mean and population SD in dB, calibration overlap and curves highlighting L=25 |
| `diagnostics.csv` | L=25, r=3 encoder mean and sampled comparisons, outside-range fraction, mean absolute index displacement and fraction of changed indices |

Both continuous and quantized SI-SDR use the same original reference.
The codec feature extractor normalizes and pads the encoder input. The
scorer removes the right padding and subtracts the continuous score from the
quantized score. Each clip gets equal weight. Pooled and matching-domain
real scales are marked in-sample. Both main tables share the single
pink softsign r=3 measurement at each level.

Draw zero uses encoder means. For each positive draw, the same cached
sample supplies its continuous control and all three softsign comparisons
with deterministic pink, sampled pink and sampled pooled real scales.
`--draws` controls both real and pink draws. Diagnostics give each
clip-draw pair equal weight. Index displacement compares to the mean
encoding with that condition's own scales. Probe checks keep sampling off
and compare the same noise at SD 0.02, 0.04, 0.08 and 0.16 and after
feature extraction. Channel deltas use the saved S02 scales as the reference.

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
