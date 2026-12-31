# Experiment setup and run records

| Stage | Workflow | Main output |
| --- | --- | --- |
| S01 | [Check the experiment stack](#check-the-experiment-stack) | Verified dependencies and model snapshots |
| S02 | [Calibrate and check VibeVoice](#calibrate-and-check-vibevoice) | Shared pink-noise scales and streaming checks |
| S03, R01 | [Run the reconstruction sweep](#run-the-reconstruction-sweep) | AudioSet scores, tables and plots |
| S04, R02 | [Prepare Open Yap conversations](#prepare-open-yap-conversations) | Source splits, mixed recordings and sentence timelines |
| Shared | [Use a run record](#use-a-run-record) | Settings, input fingerprints and progress |

Run these commands at the checkout root with Python 3.11 or newer. The
`experiments` extra installs the [shared stack](../scripts/requirements.txt),
[reconstruction dependencies](../scripts/requirements-sweep.txt) and
[Open Yap dependencies](../scripts/requirements-open-yap.txt).
The [development extra](../scripts/requirements-dev.txt) supplies pytest, Ruff
and NumPy. It also includes the Open Yap dependencies for offline fixture tests.
Use both on Local and EmpireAI Beta.

```bash
python -m pip install -e '.[experiments,dev]'
python -m pip check
```

For AudioSet, Hugging Face Datasets uses TorchCodec to decode and resample
audio. TorchCodec needs FFmpeg's shared libraries on the host. The Local
checks used FFmpeg 6.1.1.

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
python -m scripts.calibrate runs/s02/pink --seed 0
```

Each invocation makes one fresh pass through the frozen encoder with
`sample=False`. The 30 s probe goes directly to `codec.model` to preserve
its standard deviation of 0.08.
Its 720,000 samples already fill 225 complete hops.
[Section 2](specs/zfsq_training_free_sq_spec.md#2-quantizer-implementation-specification)
defines the filter and per-channel quantile. Use a new output directory if
the seed, codec revision or other run inputs change.

The output directory contains four files.

| File | Contents |
| --- | --- |
| `quantizer_config.json` | Channel count, level count and softsign limit α |
| `quantizer.pt` | PyTorch state dict with the 64 FP32 scales |
| `pink_probe.pt` | The exact FP32 waveform passed to the encoder, shaped `[1, 1, 720000]` |
| `run.json` | [Run record](#use-a-run-record) with the seed, probe SHA-256, codec revision, precision and software. `state.artifacts` maps relative filenames to SHA-256 checksums. |

Use `state.fingerprint` to identify the calibration in downstream caches.
M1 loads only the two quantizer files with
`ZeroFSQ.from_pretrained("runs/s02/pink")`. See the
[README](../README.md#basic-use) for package usage. The sweep also loads
the probe for diagnostics and checks the run inputs, file checksums and
waveform hash. Reusing the original waveform avoids any dependence on
reproducing an FFT bit for bit on another machine. If an older S02 run
lacks the waveform, run the command above in a fresh directory.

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

The [sweep](../scripts/sweep.py) measures how much reconstruction quality
changes when we round VibeVoice's continuous encoder outputs (latents) to
a finite set of values. It implements the
[quantizer validation study](specs/zfsq_training_free_sq_spec.md#quantizer-validation).
Every comparison uses the same recordings. The main experiment uses the
encoder's deterministic output. A separate diagnostic asks what changes
when the encoder adds random variation.

### What we compare

Each latent frame has 64 channels. For a channel with scale *s*, the
quantizer represents values from −*rs* to +*rs* using *L* levels. Values
outside that range saturate at the endpoints. The transform determines
the spacing of the levels. Together the channels' representable values
form the **quantization grid**.

A **condition** specifies where the scales come from, which transform to
use and the range multiplier *r*. A **family** groups conditions that
answer one question. We test every condition at each integer *L* from
3 through 64 in speech, music and environmental sound.

| Family | Question | Conditions per level |
| --- | --- | --- |
| Scale source | At *r* = 3, how much do the scales matter for each transform? | 10 sources × 3 transforms = 30 |
| Transform and range | With S02 pink scales, how do the transform and clipping range interact? | 3 transforms × 5 ranges = 15 |

The transforms are linear, softsign and bounded tanh. The five values of
*r* are 1, 2, 3, 4 and 6. The ten scale sources are the saved pink-noise
calibration, all real clips pooled, each of the three domains separately,
and five constants (0.5, 1, 2, 4 or 8) applied to every channel. For example,
linear with a constant scale of 2 and *r* = 3 spans −6 to +6 in every channel.

Both families include pink at *r* = 3 for all three transforms. We score
those three conditions once and include them in both reports. That gives
**42 distinct conditions × 62 levels = 2,604 main reconstructions per
recording**. M1, the language model experiment that uses ZeroFSQ, always
uses the saved pink scales, softsign, *r* = 3 and *L* = 25.

### How one recording is scored

1. Select the recordings once and save each original mono 24 kHz waveform.
   VibeVoice's feature extractor normalizes and pads a copy for encoding.
2. Cache the encoder means (`sample=False`, stored as `draw=0`) and two
   independent, seeded **draws** (`sample=True`, stored as `draw=1` and
   `draw=2`). A draw is a new set of latents for the same waveform. Decode
   each set without quantization and save its continuous reconstruction
   score as a baseline.
3. Before scoring any conditions, compute the real-audio scales over all
   frames in each calibration set. Each channel uses the 99.9th percentile
   of its absolute latent values. The main sweep uses encoder means. Keep
   the S02 scales fixed so every run compares against the same M1 quantizer.
4. For each condition and level, quantize the cached means on CPU. A
   **batch** stacks up to 12 reconstructions of this one recording for a
   single VibeVoice decoder call and batched scoring. Each entry is quantized
   individually because its scales, transform or level count can differ.
5. Remove the codec's right padding and compare each reconstruction with
   the same original waveform using scale-invariant signal-to-distortion
   ratio (SI-SDR). Save **SI-SDRi = quantized SI-SDR − continuous SI-SDR**
   in dB. A negative value means quantization reduced the score.

For the **sampled diagnostic**, repeat steps 4–5 at *L* = 25, softsign,
*r* = 3. Compare the S02 scales with scales fitted to sampled pink latents
and to sampled real latents pooled across domains. Use the same draw for
all three comparisons and its own continuous baseline. With `--draws 2`,
R01 samples the encoder twice per recording and twice for the saved pink
probe. Each recording adds six scores. The deterministic reference already appears
in the main sweep. We also measure the fraction outside ±3*s*, mean absolute
index displacement and fraction of indices changed relative to the encoder
means quantized with the same scales.

A separate amplitude check keeps sampling off. It compares the saved pink
waveform at SD 0.02, 0.04, 0.08 and 0.16 and after feature extraction.
The record includes the effective RMS and per-channel scale differences
from S02.

### Commands

First [calibrate VibeVoice](#calibrate-and-check-vibevoice). The sweep
defaults to `runs/s02/pink`. Use `--calibration-dir` for another S02 run.
With the model cached, the offline CPU tests exercise synthetic FLACs,
streaming, scoring, interruption and recovery.

```bash
HF_HUB_OFFLINE=1 python -m pytest -m integration scripts/tests/test_audioset.py scripts/tests/test_sweep.py
```

On a shared server, inspect `nvidia-smi` first and set `CUDA_VISIBLE_DEVICES`
to the available GPU indices. The following examples use two GPUs. The
[S03 pilot](plans/zfsq_implementation_plan.md#s03-build-the-reconstruction-sweep)
used about 10.1 GiB per worker in `nvidia-smi`, plus about 0.7 GiB on the
first GPU for the coordinator. Allow headroom on each device.

```bash
# S03 acceptance pilot with 15 seconds per domain
python -m scripts.sweep runs/s03/revised-pair --event-pilot --seconds 15 --device cuda --workers 2

# R01 full study with 10 hours per domain
python -m scripts.sweep runs/r01/study --seconds 36000 --device cuda --workers 2
```

On the local H200 server, run [`./scripts/run_r01.sh`](../scripts/run_r01.sh)
from the checkout root in tmux to start or resume R01. It uses the `zfsq`
Conda environment, puts the coordinator on GPU 1, scores on GPUs 1 and 0
and appends the sweep output to `runs/r01.log`.

The default seed is 0. Omit `--workers 2` for a single process and omit
`--device cuda` for CPU. For a shorter check, use `--levels 3 25 64` in
a fresh directory. Any subset must include 25. Adjust `--batch-size` for
decoder memory. If CPU contention slows the workers, `OMP_NUM_THREADS`
can limit threads per process for CPU tensor operations.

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
occurrence of each video ID takes precedence. After label and quota checks,
Datasets decodes each selected FLAC with TorchCodec at 24 kHz. The sampler
averages the channels to mono, preserving their arithmetic mean.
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

### Workers, restart and results

Give each run its own directory under `runs/`. Run the same command to
resume. A stop during sampling restarts the seeded stream. After the
manifest is saved, the sweep can resume with `HF_HUB_OFFLINE=1` and cached
model weights. It reuses completed latent files and committed score batches.
Use a fresh directory for changed inputs such as worker count, device type,
batch size, seed, levels, draw count or calibration.

With multiple workers the coordinator prepares all recordings and scales
once. It assigns whole recordings, longest first, to the worker with the
least audio so far. Each worker uses one GPU and writes its own SQLite
database. This keeps all comparisons for one recording together and avoids
competing writes. The coordinator verifies the run, assignments, scales and
complete score keys, then copies the rows into `scores.sqlite`. No scores
are averaged during the merge.

For separate jobs, repeat the same multi-worker command with one extra
flag per invocation. Run `--prepare-only` once, then `--worker 0` and
`--worker 1` independently for two workers. Expose one GPU to each manual
worker with `CUDA_VISIBLE_DEVICES`. After both finish, run `--merge-only`.
Keep `--device cuda` for a CUDA run even though merging uses only the CPU.
A failed worker can resume from its own database.

| Artifact | Contents |
| --- | --- |
| `run.json`, `manifest.json` | Settings, timings, peak memory, fingerprints, domain mapping, clip order and exclusions |
| `audio/`, `latents/` | Mono FP32 references, per-recording latents, draw seeds and continuous SI-SDR scores |
| `calibration.json` | Scale vectors, cached tensor checksums, pink draw seeds and amplitude checks |
| `worker-N.sqlite`, `worker-N.json` | Each worker's scores and latest timing and memory measurements for multi-worker runs |
| `scores.sqlite` | Individual measurements keyed by clip, draw, level and condition. Join `scores.condition` to `conditions.name` for the source, transform, range and scale hash |
| `scale.csv`, `shape.csv` | Summary statistics for the two families |
| `scale_linear.png`, `scale_softsign.png`, `scale_tanh.png`, `shape.png` | Scale comparisons by transform and the transform and range comparison, highlighting *L* = 25 |
| `diagnostics.csv` | Deterministic reference and three sampled comparisons, including range and index statistics |

SQLite preserves individual scores so a restart can skip completed work.
The CSVs summarize all measurements in each domain, condition and level.
NumPy computes the mean and population SD in dB (`ddof=0`) one group at
a time. Each recording has equal weight in the main results. Each
recording–draw pair has equal weight in the sampled summaries. The
`in_sample` flag identifies evaluations that contributed to their own
calibration (pooled real or matching domain).

## Prepare Open Yap conversations

The [S04 command](../scripts/prepare_open_yap.py) reads the **full extracted
delivery** under [data/open-yap-1k](../data/open-yap-1k/README.md). It expects
`conversations/manifest.json` with dataset version 2.0, transcript schema 1.1
and the full FLAC inventory. The [Hub preview](https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k)
contains 16 conversations (8.92 hours) in WebDataset archives and has a
different layout. Use `--data PATH` to select another parent of `conversations/`.

S04 tests preparation on synthetic recordings and audits the full delivery
on CPU. S05 compiles model inputs from these timelines. R02 reviews and
freezes the main dataset. The [synthetic timeline](examples/open_yap/timeline.json)
is available for inspection without the dataset or any model weights.

### Audit the delivery

```bash
python -m pytest scripts/tests/test_open_yap.py scripts/tests/test_open_yap_timeline.py
python -m scripts.prepare_open_yap runs/s04/review/seed-2 --seed 2
```

The audit reads metadata, transcripts and audio headers. It leaves the dataset
untouched. The [reader](../scripts/open_yap.py) assumes the supplied tracks are
synchronized. It requires equal sample rates and sample counts and checks each
declared duration to within one sample. It validates speaker identities, word
timings, text mapping and the supplied summary. Missing summaries cause an
exclusion. The reader warns and skips any record marked `is_segment=true`.

The run directory contains two private files. `manifest.json` lists each
eligible source, split, pseudonymous speakers, timeline path, counts and
fingerprints, plus exclusions and reasons. `run.json` records the input
identities, software, seed, aggregate report and completion state. Use a
new run directory when inputs change.

### Review the split

Each conversation connects its two speakers in a graph. A connected component
includes everyone linked through a chain of conversations. To keep speakers
in one split, the algorithm assigns whole components before windowing. It
tries 32 seeded orders, keeping additions that bring validation closer to
5% of the eligible audio duration. It retains the closest result it finds.
If the graph is connected, or only a split by whole conversations reaches
4–6%, the audit proposes a source-based split.

The audit checks every source automatically. For [R02](plans/zfsq_implementation_plan.md#r02-freeze-the-main-conversation-data),
review the following evidence before writing mixtures.

1. Reconcile the inventory, exclusions and duration against the delivery.
   Compare source assignments with the [seed 2 proposal](plans/zfsq_implementation_plan.md#s04-prepare-open-yap-conversations-and-timelines).
2. Check `state.report` for the validation fraction, distinct summaries and
   `shared_speakers`. If a speaker appears in both splits, review the tradeoff
   before accepting it with `--allow-shared-speakers-across-splits`. This flag
   concerns speaker identity across splits. Simultaneous speech within a
   recording is always retained.
3. Inspect representative interruptions, shared starts and suspect timings,
   including repeated labels for one speaker. Check the original word records
   and audio when the timing is ambiguous. Document any eligibility changes
   before freezing the split.

### Write mixtures and timelines

Repeat the reviewed audit command with `--materialize`. Allow about 346 GB
for 1,000 hours of mono FP32 audio plus space for JSON.

```bash
python -m scripts.prepare_open_yap runs/s04/review/seed-2 --seed 2 --materialize
```

The writer publishes both files together under `processed/<conversation_id>/`.
Rerunning checks the timeline fingerprint and WAV header before reuse. The
audit fingerprints the timed words separately and uses file sizes and
modification times for FLAC identity. R02 verifies full file contents.

- `mixture.wav` contains the float32 average of A and B, resampled as one
  stream with SoXR HQ to 24 kHz. It ends at `valid_samples`. The codec adds
  `padding_samples` zeros only at the end.
- `timeline.json` (schema 2) keeps the supplied summary, source and speaker
  IDs, references to the original isolated FLACs and one record per sentence.
  Each record gives its speaker, text including fillers, word range, original
  onset in seconds and starting frame.

Syntok 1.4.4 splits each speaker separately. Equal-length stand-ins for
numbered bracketed redactions protect punctuation during splitting. The saved
text uses the original words. To inspect the timing of a sentence, call
`read_words(data, timeline, speaker)` from [scripts/open_yap.py](../scripts/open_yap.py)
with the dataset root as a `Path`, the loaded timeline and the sentence's
speaker label. Slice the returned list with `[start_word:stop_word]`.
Each word's `index` points back to the original transcript before sorting.

### Read the sentence timeline

Frames are numbered from zero within each conversation. The unlabeled prefix
covers `[0, leading_frames)`. Round each sentence onset once to the nearest
3,200-sample boundary, with ties forward. For each distinct start,
[`sentence_groups()`](../scripts/open_yap_timeline.py) yields the start,
exclusive stop and ordered sentences. The stop is the next distinct start
or `num_frames`. S05 writes the labeled text before each audio segment,
following the [serialization rule](specs/zfsq_training_free_sq_spec.md#audio-language-modeling-evaluation).

In the [synthetic example](examples/open_yap/timeline.json), B starts at
1.010 s and A at 1.030 s. Both round to frame 8, so they share one audio
segment. B's label comes first because B started speaking first.

| Frames | Text before the audio segment |
| --- | --- |
| [0, 8) | Unlabeled context |
| [8, 15) | `B: Yeah. A: Uh-huh.` |
| [15, 21) | `A: No. A: No.` |
| [21, 25) | `B: Okay.` |

The audit's `starts_per_frame` histogram counts boundaries with one, two or
more sentence starts. A pair adds one to `collisions`, a triple adds two.
Overlapping speech with distinct starting frames keeps separate intervals.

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
