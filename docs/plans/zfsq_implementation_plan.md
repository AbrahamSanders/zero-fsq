# ZFSQ implementation plan and record

**Global status — S01 through S04 complete. R01 is active on Local. S05 can start on fixtures.**

| Last updated | Implementation | Main experiments | Optional work | Active stage | Next |
| --- | --- | --- | --- | --- | --- |
| 2026-12-31 | 4/16 complete | 0/8 complete | 0/3 complete | R01 | S05 |

**Inputs to confirm for main runs** — Select an external dataset authorized for voice prompting in [R07](#r07-generate-the-paired-evaluation-recordings) and confirm the EmpireAI Beta account and allocation. Local has tested the public 0.6B Base checkpoint and its tokenizer.

**Source of truth** — [zfsq_training_free_sq_spec.md](../specs/zfsq_training_free_sq_spec.md) defines the methodology and experiments. This plan fills in implementation details. Discuss any spec change with the user and obtain approval before editing it.

Relative links assume the `zero-fsq` layout. The specification’s SHA-256 is `7b7686b1457376230513e50e35d3ff2f818a128bab49cc95787f20a22ea819cd`.

## Stage ledger

| Stage | Deliverable | Requires | Status |
| --- | --- | --- | --- |
| [S01](#s01-pin-the-stack-and-define-run-records) | Pin the stack and define run records | — | Done |
| [S02](#s02-validate-vibevoice-and-the-reference-zfsq) | Validate VibeVoice and the reference ZFSQ | S01 | Done |
| [S03](#s03-build-the-reconstruction-sweep) | Build the reconstruction sweep | S02 | Done |
| [S04](#s04-prepare-open-yap-conversations-and-timelines) | Prepare Open Yap conversations and timelines | S01 | Done |
| [S05](#s05-compile-examples-and-define-the-vocabulary) | Compile examples and define the vocabulary | S02, S04 | Planned |
| [S06](#s06-adapt-qwen3-and-connect-m1-inputs) | Adapt Qwen3 and connect M1 inputs | S05 | Planned |
| [S07](#s07-implement-masking-and-m1-objectives) | Implement masking and M1 objectives | S06 | Planned |
| [S08](#s08-integrate-trainer-and-validation-metrics) | Integrate Trainer and validation metrics | S07 | Planned |
| [S09](#s09-train-and-freeze-a-grouped-fsq-bottleneck) | Train and freeze a grouped FSQ bottleneck | S05, S08 | Planned |
| [S10](#s10-connect-m2-to-the-language-model) | Connect M2 to the language model | S09 | Planned |
| [S11](#s11-implement-the-m3-continuous-sampler) | Implement the M3 continuous sampler | S08 | Planned |
| [S12](#s12-export-and-count-deployable-models) | Export and count deployable models | S08, S10, S11 | Planned |
| [S13](#s13-generate-streaming-conversations-in-batches) | Generate streaming conversations in batches | S12 | Planned |
| [S14](#s14-score-generated-conversations) | Score generated conversations | S05 | Planned |
| [S15](#s15-measure-throughput-and-check-reporting) | Measure throughput and check reporting | S08, S12, S13, S14 | Planned |
| [S16](#s16-qualify-distributed-training-and-inference) | Qualify distributed training and inference | S15 | Planned |
| [R01](#r01-run-the-audioset-study) | Run the AudioSet study | S03 | Active |
| [R02](#r02-freeze-the-main-conversation-data) | Freeze the main conversation data | S05 | Planned |
| [R03](#r03-fit-the-final-m2-bottleneck-and-encode-groups) | Fit the final M2 bottleneck and encode groups | S09, S10, R02 | Planned |
| [R04](#r04-train-and-export-m1) | Train and export M1 | S16, R02 | Planned |
| [R05](#r05-train-and-export-m2) | Train and export M2 | S16, R03 | Planned |
| [R06](#r06-train-and-export-m3) | Train and export M3 | S16, R02 | Planned |
| [R07](#r07-generate-the-paired-evaluation-recordings) | Generate the paired evaluation recordings | R04, R05, R06 | Planned |
| [R08](#r08-score-benchmark-and-reconcile-the-results) | Score, benchmark and reconcile the results | R01, R07 | Planned |
| [X01](#x01-check-gguf-and-llama-cpp-python-for-m1-and-m2) | Check GGUF and llama-cpp-python for M1 and M2 | S13 | Planned |
| [X02](#x02-check-hybrid-m3-inference) | Check hybrid M3 inference | X01 | Planned |
| [X03](#x03-run-the-short-ordinal-ablation) | Run the short ordinal ablation | R04 | Planned |

## How to run one stage in a fresh session

S stages implement and test the code. R stages run the full experiments. X stages are optional. Use the same entry points for fixtures and full runs. A fixture test alone cannot complete an experiment.

1. **Start.** Find the implementation checkout. Check repository instructions and local changes. Read the spec alongside this plan, compare its revision with the recorded hash and investigate changes relevant to the stage. Leave the spec untouched.
2. **Resume.** Use the [ledger](#stage-ledger) for stage status. Take the named stage or the next eligible stage in the header. Check prerequisite records, code and run evidence. Mark the stage `Active`, date the header and identify any resumed work.
3. **Implement and review.** Follow the [environment and handoff rules](#execution-environments-and-handoffs). Prefer existing packages, small fixtures and one implementation per behavior. Run the acceptance checks, review against the cited spec sections and update the [stage record](#stage-record).
4. **Close or pause.** Follow `Planned → Active → Review → Done`. Mark `Done` only when checks pass and material findings are settled. A feasibility check may document an unsupported path with evidence. For `Waiting`, record the missing input, last good checkpoint or job ID, log location, exact next command and expected evidence. Continue independent work. Mark declined optional work `Skipped` with a reason.
5. **Hand off.** Update the ledger, global status, counts, date, blockers and next eligible stage together. Track implementation and experiment completion separately. If an input changes, reopen affected stages and link the original evidence to its replacement.

### Stage record

**Pending** means implementation and review are pending and tests have not run. On first update, replace the stage’s record line with the three fields below. Append dated entries for retries.

| Field | What to record |
| --- | --- |
| **Implementation notes** | Revision or changed paths, decisions, exact invocation, artifact locations and IDs, next action. |
| **Test results** | Commands, environment, device count, measured versus expected results, failures and unrun checks. |
| **Review settlements** | Self-review or user review, each issue, disposition, rationale and confirming check or follow-up ID. For a clean review, state what was checked and that no issues remain. |

Link to long logs, manifests and plots in the run store. Never include credentials, private transcripts, audio or participant identifiers here.

## Shared decisions

Test proposed defaults in the pilot. Freeze data, scoring, sampling and training settings before comparison. Apply changes to all affected runs.

| Contract | M1 · ZFSQ | M2 · trained GFSQ | M3 · CALM |
| --- | --- | --- | --- |
| Stored target per frame | 64 local indices in 0–24 | 8 local indices in 0–2,015 | 64 continuous values |
| LM input before projection | 64 inverse-softsign values | 32 quantized coordinates | 64 standardized values |
| Acoustic prediction | 64 × 25, CE + 0.5 × normalized CRPS | 8 × 2,016, CE | One conditional 64D sample |
| Input at deployment | Sum 64 folded rows | Sum 8 folded rows | Keep trained affine input |
| Decoder input | Dequantized 64D frame | Frozen learned 32→64 map | Undo standardization |

Each frame occupies **one LM position**. All arms share unmodified starting checkpoints, text tokenizer, controls, example order, context policy, supervision masks, optimizer, schedule and two full LM epochs. Freeze the codec for all main runs. Report M2 pretraining costs separately. Label any fine-tuned M2 decoder as a distinct variant.

**Development path.** Use synthetic two-speaker fixtures and 0.6B Base. Reserve tiny random models for isolated unit tests. For the first M1 training smoke test, follow S01 → S02 → S04–S08. S09–S10 and S11 independently extend this training path. S12–S13 test export and generation across arms. S03 and R01 form the independent AudioSet study. Respect the separate prerequisites for real data, large weights and cluster runs. Avoid separate training frameworks, format converters and generic plugin systems.

**Reproduction.** Keep the [experiment guide](../experiments.md) in stage order. Once the workflows are complete, provide Bash scripts that run the documented commands end to end using the same inputs, checks and restart procedures.

### Package and experiment layout

| Directory in `zero-fsq` | Contents |
| --- | --- |
| `src/zero_fsq/` | Pip-installable quantizer. Export `ZeroFSQ` via `from zero_fsq import ZeroFSQ`. PyTorch is its only runtime dependency. |
| `tests/` | Core package tests. |
| `scripts/` | Codec adapter, sweeps, data preparation, Qwen3 extensions, M2 and M3, training, inference, scoring, experimental tests, dependency manifests, Accelerate configs and SLURM scripts. |
| `scripts/tests/` | Tests for scripts and experimental workflows. |
| `docs/specs/` | Specifications, protocols and preliminary validation materials. |
| `docs/plans/` | Implementation plans and stage records, including this file. |
| `data/open-yap-1k/` | User's full delivery of the Open Yap 1k dataset. |
| `runs/` | Git-ignored experiment outputs, checkpoints, acceptance artifacts and caches of project-generated data. |

Keep all project content under the checkout root. Keep build metadata at the root and limit package discovery to `src/`. Experiments import the installed quantizer. Give each run its own directory under `runs/` and share project-generated data under `runs/cache/`. Follow the [Open Yap layout](../../data/open-yap-1k/README.md) for the dataset's `processed/` mirror.

Use native library caches for external dependencies. For Hugging Face Hub downloads, leave `HF_HOME` and the cache directory at their environment defaults. Pin model and tokenizer revisions independently of the cache location.

### Execution environments and handoffs

| Environment | Work |
| --- | --- |
| **Local** | Research server without SLURM. Development, automated tests, S01–S15, S16 generation checks, R01–R02, R07–R08 and X01–X02. A small number of GPUs should be available for local experiments. |
| **EmpireAI Beta** | Bare-metal SLURM with Miniconda. S16 distributed checks, R03–R06 training and optional X03 training. Use the test partition for preparation. |

**The user** authenticates, enters account details, transfers files by SFTP and submits jobs. Do not handle credentials or submit jobs. Prepare reproducible scripts, external Accelerate configs, staging manifests, verification commands and restart instructions.

1. **Stage inputs.** Place the Beta checkout under `/projects` for durable storage. Preserve checkout-relative paths for project files and stage external snapshots in the native library caches used by the job. Verify destination fingerprints for code, dependency manifests, model and tokenizer snapshots, data and caches. Run the [offline stack checks](../experiments.md#check-the-experiment-stack) in a `beta_test` job before qualification.
2. **Track jobs.** Distinguish scripts ready for submission, submitted jobs and verified outcomes. Use `Waiting` during handoffs. Inspect the user’s latest logs, manifests and checkpoints before retrying or closing a stage.
3. **Return results.** Have the user return consolidated weights, exports, metadata and evidence by SFTP to Local for verification, generation and reporting. Keep resumable checkpoints on EmpireAI Beta.

Confirm partition, QoS and allocation limits against current site rules before the first job. Use these planning values for SLURM templates.

| SLURM partition | QoS | Intended use |
| --- | --- | --- |
| `beta_test` | `test` | Qualification and preparation within one hour per job. Use `--gres=gpu:1` for caching. Beta has no CPU-only partition. Split long preparation into resumable jobs. Request multiple GPUs for distributed checks. |
| `beta` | `standard` | Production training, up to 48 hours. Request full four-GPU trays with `--gres=gpu:4` per node. |
| `beta_long` | `long` | Longer production runs up to seven days, subject to allocation and current limits. |

Use mirrored Miniconda environments on Local (x86-64) and EmpireAI Beta (ARM64). Activate the same environment name and share manifests under `scripts/`. No platform-specific builds, manifests or architecture checks are needed. Schedule lengthy caching outside production wall time. Stay below 16 nodes for bare-metal jobs unless the site confirms larger runs.

Use EmpireAI’s [hardware overview](https://empireai.freshdesk.com/support/solutions/articles/157000363466-alpha-beta-hardware-2026-2027-), [getting started guide](https://empireai.freshdesk.com/support/solutions/articles/157000374441-empire-ai-getting-started-alpha-grace-beta-), [Beta job submission and QoS](https://empireai.freshdesk.com/support/solutions/articles/157000375992-empire-ai-beta-job-submission-and-qos-overview), [GB200 NVL72 guide](https://empireai.freshdesk.com/support/solutions/articles/157000373786-getting-started-on-the-nvidia-gb200-nvl72) and [storage guide](https://empireai.freshdesk.com/support/solutions/articles/157000376738-empire-ai-storage-architecture-user-workflow-guide).

## Implementation stages

### S01 Pin the stack and define run records

**Requires** an implementation checkout and the spec  ·  **Spec** §§2–4

1. **Dependencies.** Set up the [package layout](#package-and-experiment-layout) and shared experiment manifests. Start with Python 3.11+, PyTorch, Transformers, Tokenizers, Datasets, Accelerate, safetensors and pytest. Pin a Transformers build supporting Qwen3, VibeVoice, Cohere ASR v2 and Nemotron 3 Diarization. [Cohere’s card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) requires ≥5.27.0. Verify both evaluation classes. Isolate evaluation or GGUF dependencies only if necessary.
2. **Checkpoints.** Pin the fast tokenizer and model to the **same Base repository and revision**. Use [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) for Local development and automated integration tests and [Qwen/Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) for the main comparison. Optional sizes are `Qwen/Qwen3-4B-Base`, `Qwen/Qwen3-8B-Base` and `Qwen/Qwen3-14B-Base`. Record package versions, matching Transformers commit, [codec](https://huggingface.co/microsoft/VibeVoice-AcousticTokenizer) revision, hardware and precision. Pin datasets and scorers as used. Exclude private inputs and large artifacts from source control.
3. **Run records.** Save resolved config, seeds, data and model fingerprints, output path, resumable state and metric history. Reuse Trainer state and Datasets fingerprints where sufficient. Give each independent recording an ID to track stream continuity.

**Acceptance.** Build the wheel, inspect its contents and dependency metadata, and test core imports in isolation. On Local, round-trip 0.6B Base and its tokenizer in the shared environment. Verify deterministic fixture IDs and stale-cache rejection after a relevant config change. Save runnable commands.

**Implementation notes** — 2026-12-26. Started from `810342c` with the planning spec hash confirmed. The wheel exports `ZeroFSQ` with unit or supplied scales. The [pins and loader](../../scripts/stack.py) and [run records](../../scripts/records.py) live outside the wheel. See the [experiment guide](../experiments.md) and [package testing guide](../package_testing.md) for reproducible commands. S02 adds codec calibration and streaming checks. S04 can start independently on fixtures.

2026-12-27. Moved the original S01 evidence to `runs/s01/`, preserving the key of `verified/run.json` (prefix `3e979250c68e`) and the wheel checksum in `wheel-z9lyEthI/`. The [stack integration tests](../../scripts/tests/test_stack.py) now run directly through pytest. The original JSON record is historical.

**Test results** — Local Python 3.12.13, AMD EPYC 9335, four CPU threads, zero GPUs. Both Ruff checks and `python -m pip check` passed. `python -m pytest` passed 13 tests and `python -m pytest -m integration` passed two. The 0.6B Base round trip passed online and offline with 151,669 fast tokenizer entries, eight unchanged prompt IDs and zero maximum absolute FP32 logit error. VibeVoice, Cohere ASR v2 and Nemotron 3 Diarization resolved through their auto classes on `meta`. Their real weights and the larger Qwen checkpoints were outside this check. CI's other Python versions were not run locally.

2026-12-27. Repeated the checks on the same local CPU setup. Both Ruff checks and `python -m pip check` passed. The default and integration suites passed 13 and four tests respectively. The three targeted stack checks passed offline (`runs/s01/stack.xml`). The rebuilt wheel in `runs/s01/wheel-pFlSJAKE/` passed isolated installation and encode/decode checks. Beta execution remains pending.

**Review settlements** — The installed Qwen3 source matched the recorded Transformers 5.27.1 commit. Inspection found only the core package and distribution metadata, with PyTorch the sole unconditional dependency. The isolated CPU install worked without NumPy or experiment packages. An initial exact comparison at unit scale differed by 5.96×10⁻⁸. Centering the grid before scaling gave exact outputs 0, 1, 3, 3 for indices 12, 20, 24, 24. Rechecked deterministic recording IDs, Trainer state recovery, Datasets fingerprints and refusal to reuse or overwrite stale records. No S01 findings remain open.

2026-12-27. User review retained the quantizer, unit-scale initialization and stream keys. The §2 reference decoder now uses the centered FP32 grid described in the accompanying note. Its outputs matched the package exactly at every index for L=3…64 with FP32, FP16 and BF16 outputs. The run writer now keeps outputs under `runs/`, and the tests check that directory symlinks cannot redirect a run outside it.

2026-12-27. Restored native library caching for external dependencies. After removing the redundant checkout-local Hub links, the pinned Qwen model and tokenizer passed the offline round trip from the default Hugging Face cache. The S01 artifacts remain under `runs/s01/`.

### S02 Validate VibeVoice and the reference ZFSQ

**Requires** S01  ·  **Spec** §2  ·  [VibeVoice streaming](https://huggingface.co/docs/transformers/en/model_doc/vibevoice_acoustic_tokenizer#streaming)

1. **Codec.** Build the shared adapter and frame fixtures. Run `microsoft/VibeVoice-AcousticTokenizer` in eval mode with `sample=False`. Use 24 kHz mono, a 3,200-sample hop and a frame rate of 7.5 Hz. Save valid length before the pinned feature extractor normalizes and pads each recording or live chunk. Map the native layout explicitly to `[B,T,64]`, including 64-frame clips.
2. **Calibration.** Use §2’s `ZeroFSQ` directly in `src/zero_fsq/`. Pass the codec to calibration from `scripts/`. Keep layout conversion and persistence separate from the math. Encode one seeded 30 s pink probe (720,000 samples, 225 frames, 80 Hz floor, SD 0.08). Per channel, take the linearly interpolated 0.999 quantile of absolute values, floored at 1e−5. Save FP32 scales, probe seed and fingerprint, codec revision, dtype, L=25 and α=0.75. Reuse this calibration across shards, ranks, losses and exports.
3. **Streaming.** With `use_cache=True`, maintain separate encoder and decoder `padding_cache` objects across chunks. Reset between independent recordings. Quantize in FP32 and compute reconstruction values in FP32 on demand.

**Acceptance.**

- Round-trip every grid point. Check monotonicity, symmetry, saturation and finiteness. Inputs 0, s, 3s, 4s must yield indices 12, 20, 24, 24 and reconstructions 0, s, 3s, 3s.
- Set tolerances in advance and log errors. Suggested FP32 starting tolerances are 1e−5 absolute and relative. Calibrate BF16 separately against unfused references and record tolerances before export tests.
- Compare cached encoding against one uncached pass over the concatenated, independently normalized chunks. Compare framewise decoding against one whole-sequence call. Check the first and last frames, length, cache reset and scale reload. Never trim individual chunks to hide drift.
- Install the wheel in a clean PyTorch environment without experimental dependencies or Transformers. Test `from zero_fsq import ZeroFSQ` and encode/decode. Confirm the wheel contains no experimental modules.

**Implementation notes** — 2026-12-27. Started from `06daab4` with the specification hash confirmed. The first calibration in `runs/s02/calibration/run.json` (fingerprint prefix `74a6b9ddf167`) and its repeat in `runs/s02/recheck/` are historical.

2026-12-28. Reviewed `653c6a5`. Ran `python -m scripts.calibrate runs/s02/review --seed 0` on the cached snapshot. The [calibration script](../../scripts/calibrate.py) passes the 720,000-sample probe directly to the raw encoder to preserve SD 0.08. Its 225 frames yielded exactly the original 64 FP32 scales and probe SHA-256 prefix `1d0f56035c53`. This calibration was used for the initial S03 pilot. The [quantizer](../../src/zero_fsq/quantizer.py) reads `quantizer_config.json` and `quantizer.pt`. The record contains provenance, relative file paths, checksums and calibration fingerprint prefix `033ff070f456`. See the [experiment guide](../experiments.md#calibrate-and-check-vibevoice) for commands.

**Test results** — Local Python 3.12.13, PyTorch 2.16.0, Transformers 5.27.1, AMD EPYC 9335, four CPU threads, zero GPUs. The original run passed 25 default and six integration tests. Its wheel and test evidence remain under `runs/s02/`.

2026-12-28. Both Ruff checks and `python -m pip check` passed. `python -m pytest` passed 32 tests. `python -m pytest -m integration -v -rP` passed seven offline, with standard output saved in `runs/s02/review/integration.log`. The [isolated wheel](../package_testing.md#inspect-the-core-wheel-in-isolation) in `runs/s02/wheel-AroohLyQ/` loaded the real quantizer and round-tripped all 1,600 grid values without NumPy, Transformers or experiment code. The complete-recording batch matched the feature extractor and raw model exactly. GPU execution and the other CI Python versions were outside this check.

2026-12-28. After removing the padding override, both Ruff checks passed on the same CPU setup. `python -m pytest` passed 34 tests and `python -m pytest -m integration -v -rP` passed seven offline. Complete recordings still matched exactly and the errors below were unchanged.

The revised [64-frame fixture](../../scripts/tests/test_vibevoice.py) encoded 204,677 valid samples in chunks of 19, 44 and one frame with different microphone levels. The [adapter](../../scripts/codec.py) normalized each chunk independently and the extractor appended 123 zeros to the last. All 4,096 indices matched. Both decoders returned all 204,800 samples. Encoder and decoder cache resets had zero error. The table reports maximum absolute differences between implementations. S03 measures reconstruction quality against original audio.

| Computation | Reference | Maximum absolute error | Acceptance |
| --- | --- | --- | --- |
| FP32 cached encoder, three chunks | One uncached encoder pass over the same normalized chunks joined after feature extraction | 7.63×10⁻⁶ | Absolute and relative tolerances 10⁻⁵ |
| FP32 framewise continuous playback | One decoder call on all 64 continuous frames | 1.37×10⁻⁵ | Absolute 2×10⁻⁵, relative 10⁻⁵. Relative RMS 4.78×10⁻⁶ < 10⁻⁵ |
| FP32 framewise M1 playback | One decoder call on the same 64 dequantized frames | 1.00×10⁻⁵ | Same playback limits. Relative RMS 6.32×10⁻⁶ < 10⁻⁵ |
| FP32 sum of 64 channel contributions | Direct FP32 affine projection of the dequantized frames | 4.77×10⁻⁶ | Absolute and relative tolerances 10⁻⁵ |
| BF16 sum of 64 individually rounded contributions | Direct BF16 affine projection of the same frames | 0.125 | Relative RMS 0.389% < 1% |

**Review settlements** — 2026-12-27. At the initial FP32 absolute and relative tolerances of 10⁻⁵, three M1 samples exceeded the limit. Repeating the same comparison in FP64, including RMS normalization in the diagnostic process, reduced the peak to 4.99×10⁻¹⁴ (original revision `653c6a5`, `runs/s02/roundoff-final.txt`). This isolated numerical roundoff. Before retesting, raised only the waveform absolute tolerance and added the relative RMS limit above. No chunk trimming or model changes were needed. Use the FP32 projection limits and the separate 1% BF16 relative RMS limit for S12's projection checks. The seeded 64→128 affine fixture sets the tolerance in advance of real exports.

2026-12-28. Calibration runs once per invocation and loading needs no seed or experiment environment. The pinned extractor handles ordinary audio and each live chunk. Only the cache test constructs a matched waveform for the uncached reference. The development extra includes NumPy for adapter tests, while the core still requires only PyTorch. The calibration command uses native Hub caching and the tests use ordinary pytest output. The S03 diagnostics and S07 jitter rationale below preserve the main M1 settings. No S02 findings remain open.

2026-12-28. The [adapter](../../scripts/codec.py) uses the extractor's configured padding and warns at initialization if it differs from the 3,200-sample hop. The frame count still rounds up from the original sample count so a dropped final frame is detectable. [Unit tests](../../scripts/tests/test_codec.py) cover both cases. The [experiment guide](../experiments.md#calibrate-and-check-vibevoice) links to the executable checks.

2026-12-29. The [calibration script](../../scripts/calibrate.py) now saves the exact waveform separately in `pink_probe.pt`. With the Hub offline and four CPU threads, `python -m scripts.calibrate runs/s02/pink --seed 0` produced the same probe hash and identical FP32 scales as `runs/s02/review`. The new fingerprint starts with `6eb9c6b8d6c1`. Use `runs/s02/pink` for M1 and S03. Loading verifies the saved probe without changing the thread count. The portable quantizer still needs only its two files.

### S03 Build the reconstruction sweep

**Requires** S02  ·  **Spec** §§1–2 and §4 “Quantizer Validation”

Use the same sweep script for fixture tests, a small pilot and the [full R01 study](#r01-run-the-audioset-study). Preserve [si_sdri.py](../specs/si_sdri.py) and the four preliminary `sisdri_vs_L_*.png` plots in `docs/specs/`. Require an explicit output directory under `runs/` for manifests, caches, scores, aggregates and figures.

1. **Sampling.** Use Datasets to sample the unbalanced training split of [agkphysics/AudioSet](https://huggingface.co/datasets/agkphysics/AudioSet) with a fixed seed. Freeze a versioned mapping from ontology IDs to disjoint speech, music and environmental sound categories. Reject ambiguous or unmapped clips, deduplicate video IDs and log exclusions. Fill each domain's quota in sampled order by decoded duration, trimming only the last clip if needed. Use small quotas for the pilot and 10 h per domain for R01.
2. **Scoring.** Adapt only the preliminary script’s zero-mean SI-SDR calculation in `scripts/`. Importing the script launches its sweep. Cache each clip’s valid samples or stable source, continuous latents and continuous reconstruction score. Measure both SI-SDR scores against **the same original waveform**. Report quantized minus continuous SI-SDR in dB. Align once, remove only known codec padding and log silent or invalid references.
3. **Sweep.** Support both families below for every integer L=3…64 in each domain. Compare conditions on the same clip IDs. Both families include S02 pink scales at r=3 for all three transforms. Score each shared condition once per clip and level and reuse it in both sets of tables and plots.
4. **Results and resume.** Save each completed SI-SDR difference and its calibration provenance in a table keyed by clip ID, level, condition and, when sampling, draw ID. On restart, verify the run inputs and skip keys already in the table. Use NumPy to compute each domain's count, mean and population SD per condition and level from the saved results. Highlight L=25 on each curve.
5. **Parallel scoring.** Freeze sampling, latents and scales once. Balance workers by duration, keeping each recording on a single worker. Give each worker its own resumable database. Check the assignment, calibration and exact set of score keys before combining rows and computing summaries.

| Family | Hold fixed | Vary |
| --- | --- | --- |
| Scale source (30) | Each of linear, softsign and bounded tanh in turn at r=3 | S02 probe, pooled real scales, each domain’s real scales, global c ∈ {0.5, 1, 2, 4, 8} |
| Transform and range (15) | S02 probe | Linear, softsign, bounded tanh from §4, each at r ∈ {1, 2, 3, 4, 6} |

Use the same per-channel percentile for real scales. Flag pooled and same-domain results as in-sample where clips overlap. The constant scales and alternative ranges are diagnostic. Keep M1’s operating point fixed.

**Supplementary checks agreed during S02 review.** Start at L=25, r=3. Use the standard feature extractor on each real clip. Pair the same clips across conditions and keep these results separate from the main sweep.

| Calibration latents | Evaluation latents | Question |
| --- | --- | --- |
| S02 deterministic pink | Encoder means | How does the reference perform? Reuse the main result. |
| S02 deterministic pink | Sampled | Do the same scales cover VAE sampling variability? |
| Pink, pooled across seeded VAE draws | Sampled | Does including encoder noise in calibration help? |
| Real clips, sampled | Sampled | How does a matched real-audio calibration compare? |

Use two seeded encoder draws per recording and two for the pink probe. For each clip and draw, cache the sampled latent once and use it for both the continuous reference and every quantized reconstruction. Record seeds, draw counts and calibration overlap. Report SI-SDR changes, the fraction of values outside ±3s, and index displacement from deterministic encoding with the same grid. These diagnostics can inform the optional S07 jitter experiment.

Also compare the same pink realization at the prescribed SD 0.08, after the codec feature extractor's normalization and at several controlled amplitudes. Hold encoder sampling off for this comparison. Record effective probe RMS and scale changes by channel.

**Acceptance.** S03 establishes correctness and estimates cost. R01 measures reconstruction quality across all 30 h and 62 levels. S03 has no minimum quality score.

- **Offline unit tests.** Check SI-SDR scale invariance, a 0 dB difference for identical reconstructions and a negative difference for known degradation. Verify finite, matching endpoints across transforms at each r, clipping and even and odd L. Match r=1 linear to the preliminary method and r=3 softsign to S02. Check deterministic sampling, ambiguous and duplicate labels, all 42 unique main conditions per level, paired clip IDs, summary statistics and skipping completed results.
- **Integration test.** Run the pinned VibeVoice codec on a few fixture clips and a subset of levels including L=25. Exercise both families and verify that paired sampled reconstructions share the same latent draw. Check the run record, manifest, caches, result rows, tables and plots. Interrupt and resume one worker, merge the workers and compare all rows and aggregates to an uninterrupted single process. Confirm `docs/specs/` is unchanged.
- **AudioSet pilot.** Run a small sample from each domain to check ingestion, label filtering and decoded durations. Measure elapsed time, peak memory and storage. Compare one and two GPUs. Estimate R01 cost for (30 + 15 − 3) × 62 = 2,604 main reconstructions per clip, or 78,120 audio hours for 30 h of input. Budget the supplementary checks separately.

#### Initial pilot, superseded by the [revised pilot](#revised-pilot)

**Implementation notes** — 2026-12-28. Started from `3c026ae` with the spec hash confirmed. The [sweep](../../scripts/sweep.py) uses the [AudioSet sampler](../../scripts/audioset.py), [cached controls](../../scripts/sweep_cache.py), [quantization and SI-SDR](../../scripts/reconstruction.py) and [SQLite results](../../scripts/sweep_results.py). The [experiment guide](../experiments.md#run-the-reconstruction-sweep) gives the pilot, offline and R01 commands. S02 fingerprint `033ff070f456` supplied the fixed scales. The shared codec defaults to deterministic encoding. Only supplementary checks enable sampling.

Ran `CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 python -m scripts.sweep runs/s03/pilot --event-pilot --seconds 15 --seed 0 --device cuda` after checking GPU availability. The run key starts with `d088c1e78b4c`, manifest `1998a4c67f49` and calibration `f0ccabfac864`. The pilot uses individual events from the first 800 metadata rows of the pinned unbalanced training split. The two Music events are isolated wood block and gong. Use the unrestricted seeded stream for R01. No R01 quality conclusions follow from this pilot.

**Pilot results** — One Local H200 NVL, four CPU threads, FP32, batch size 12. Each domain supplied exactly 360,000 valid samples, one 10 s clip and the first 5 s of a second clip. Of 356 candidates, six were accepted, 73 mixed domains, 42 had unmapped labels, 131 arrived after their quota filled and 104 fell outside the pilot percussion selection. All 8,928 main scores and 36 supplementary scores were finite. Recomputed all 4,662 aggregate rows from the database and checked its integrity. A repeat with `HF_HUB_OFFLINE=1` inserted zero scores. A fresh run in `runs/s03/recheck` with `--levels 3 25 64` reproduced the manifest byte for byte and all 468 overlapping result rows exactly.

Wall time was 103.4 s, including 95.92 s of main scoring and 0.413 s of sampled scoring. Peak process RSS was 4,671 MiB and peak allocated CUDA memory was 6,844 MiB. The run occupied 7.08 MB after regenerating the figures with detail panels. Native HF caches are separate.

**Original 24-condition estimate** — Scaling 45 s of input by 2,400 to 30 h gives about 64 H200 hours for 44,640 decoded audio hours of main scoring. Two draws add 180 quantized audio hours, about 17 minutes at pilot speed, plus 60 continuous audio hours and the sampled encodes. Budget ingestion, calibration, reporting and storage separately. Expect about 10.4 GB of FP32 audio, 0.65 GB of latents and roughly 2.4 GB of SQLite results for about 10,800 clips, plus metadata, temporary space and library caches. Network speed, clip lengths and GPU contention can change these projections. The original pilot used one process.

**Test results** — Local Python 3.12.13, PyTorch 2.16.0, Transformers 5.27.1, Datasets 5.2.0. Both Ruff checks and `python -m pip check` passed. On four CPU threads with the Hub offline, `python -m pytest` passed 45 tests and `python -m pytest -m integration -v` passed nine. The 2026-12-30 rerun of `ed71009` saved standard pytest output in `runs/s03/default.log` and `runs/s03/integration.log`. The [restart test](../../scripts/tests/test_sweep.py) interrupted after 12 rows. All 234 final rows, the manifest and three CSV files matched the uninterrupted run exactly. Tests also rejected stale inputs and damaged caches. The full streaming path used synthetic Parquet shards. Live AudioSet checks used the selective pilot. R01, cluster runs and the other CI Python versions remain unrun.

**Review settlements** — Shuffled `Audio(decode=False)` examples still requested TorchCodec. Reading the raw Parquet bytes and using SoundFile passed the seeded multi-shard test. An early metadata-only process exited while Arrow still had pending reads. Draining the first metadata shard before selecting the pilot pool resolved the shutdown failure and preserved the selected order. Replaying the S02 FFT with its original CPU thread count reproduced the exact waveform hash. The largest GPU versus S02 CPU scale difference at the prescribed SD was 0.00691 or less. Only the saved S02 scales enter the main pink comparisons. The preliminary script, four plots and spec remain unchanged.

#### Revised pilot

**Implementation notes** — 2026-12-29. Revised `ed71009` after review. The [experiment guide](../experiments.md#run-the-reconstruction-sweep) describes the 42 conditions, controls and two sampled encoder draws. The [sampler](../../scripts/audioset.py) uses Datasets with TorchCodec 1.0.0 and the native HF caches. The [sweep](../../scripts/sweep.py) quantizes individual entries on CPU and batches decoding and SI-SDR. The [workers](../../scripts/sweep_shards.py) own disjoint recordings and write separate SQLite files. The [report](../../scripts/sweep_results.py) computes NumPy statistics after the merge and plots each scale comparison separately.

After checking GPU availability, ran these commands on Local with FP32, seed 0, batch size 12 and four CPU threads per process. The thread count was a local tuning choice.

```bash
CUDA_VISIBLE_DEVICES=1,0 OMP_NUM_THREADS=4 python -m scripts.sweep runs/s03/revised-pair --event-pilot --seconds 15 --device cuda --workers 2
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 python -m scripts.sweep runs/s03/revised-single --event-pilot --seconds 15 --device cuda
```

| H200 NVLs | Run key prefix | Calibration prefix | Main scoring | Sampled scoring | Total wall time | Run size |
| --- | --- | --- | --- | --- | --- | --- |
| One | `e0e0496e26c9` | `518ae3a75016` | 168.24 s | 0.414 s | 187.48 s | 8.82 MB |
| Two | `b2cf1eb0e2e6` | `6f514d676775` | 92.53 and 75.70 s | 0.229 and 0.187 s | 109.15 s | 11.06 MB |

Both runs selected the same six clips from 356 candidates with manifest prefix `17d6eeaa71af`. Each domain contributed 360,000 samples, split into 10 s and 5 s. Exclusions matched the initial pilot. Music was limited to wood block and gong events. The two workers handled 25 s and 20 s concurrently, three recordings each. The scoring phase including worker startup took 96.30 s. The highest recorded process RSS was 4,750 MiB. Each worker peaked at 6,845 MiB of PyTorch CUDA allocations. During simultaneous scoring, `nvidia-smi` showed 10,368 MiB per worker plus 694 MiB for the coordinator on the first GPU.

**Test results** — Local Python 3.12.13, PyTorch 2.16.0, Transformers 5.27.1, Datasets 5.2.0 and FFmpeg 6.1.1. Both Ruff checks and `python -m pip check` passed. With the Hub offline and CUDA hidden, `python -m pytest` passed 51 tests and `python -m pytest -m integration -v` passed nine. The 2026-12-30 rerun saved standard pytest output in `runs/s03/revised-default.log` and `runs/s03/revised-integration.log`. The [restart test](../../scripts/tests/test_sweep.py) interrupted one worker after 12 rows and recovered all 396 rows exactly. The [merge tests](../../scripts/tests/test_sweep_shards.py) rejected stale, incomplete and misassigned results while preserving a prior valid database.

The pilot databases passed SQLite integrity and foreign key checks. All 15,624 main and 36 sampled rows matched exactly between one and two GPUs. The manifest and three CSVs were byte-identical. Independently checked 5,580 scale rows, 2,790 transform and range rows and 12 diagnostic rows against the individual measurements. See `runs/s03/revised-parity.txt`. Repeating the two-worker command with `--merge-only`, the Hub offline, CUDA hidden and one CPU thread reproduced all three CSVs and four figures byte for byte in 1.53 s without scoring.

**Review settlements** — Both workers used the same fixed S02 scales, cached controls and sampled scales. The calibration file fingerprints differ across worker counts because the latent files include the run key. All scale vectors, probe checks and seeds matched. The largest absolute scale difference between GPU and S02 CPU at SD 0.08 was 0.00690. Saving the probe removed the thread override. The public quantizer, spec, preliminary script and figures are unchanged. The ordinary stream was checked with synthetic Parquet shards. Live ingestion used the event pilot. R01, cluster runs and other CI Python versions remain unrun.

2026-12-30. The [sweep module](../../scripts/sweep.py) now defines the key terms and points to the [experiment guide](../experiments.md#run-the-reconstruction-sweep) for the methodology. Both S03 pilots use plain-text pytest logs.

**R01 estimate** — For 30 h of audio, main scoring requires 78,120 decoded audio hours. Scaling the pilot by 2,400 gives about 112 H200 hours, or 56 hours on two equally loaded GPUs and about 62 hours with the pilot's imbalance. Two draws add 180 quantized audio hours (about 17 GPU minutes), 60 continuous audio hours and the sampled encodes. Budget sampling, control preparation, merge and reporting separately. With roughly 10,800 recordings, allow about 10.4 GB of FP32 audio, 0.65 GB of latents, 4 GB of worker databases and 4 GB for the combined database, plus temporary space for merging and sorting, metadata and native caches. Clip lengths, network throughput and GPU contention will affect actual costs.

### S04 Prepare Open Yap conversations and timelines

**Requires** S01  ·  **Spec** §4 “Audio Language Modeling Evaluation,” including the interruption example

1. **Manifest.** Distinguish the [Hub sample](https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k) (16 conversations, 8.92 h, WebDataset) from the [full delivery](https://theagenticdatacompany.com/open-yap-1k). Use complete conversations with supplied summaries. Exclude missing summaries and unreliable mappings. Warn and skip records marked `is_segment=true`.
2. **Split.** Before windowing, group speakers by connected component and keep each source intact. Prefer a seeded, speaker-disjoint split near 95/5 by duration. Report actual sizes, repeat speakers and held-out summary count. If components prevent this split, propose a split by whole conversations and review any speakers shared across splits before materialization.
3. **Audio.** Assume the delivered tracks are synchronized. Check for identical sample rates and sample counts, and verify the declared durations. Mix (A+B)/2 in float, resample to 24 kHz and retain isolated originals for enrollment.
4. **Sentences.** Inspect punctuation coverage. Use a pinned splitter per speaker and retain fillers. Store each sentence's speaker, text, word range, original onset and snapped start. Load word timings separately from the source transcript for diagnostics.
5. **Shared starts.** Sort by original onset, then speaker and transcript order. Round each onset **once** to the nearest frame, with ties forward. Each distinct start defines one half-open interval ending at the next distinct start or the source end. Count collisions, retain every label and preserve the leading offset and stable source frame indices for S05.

**Acceptance.** Reproduce the §4 interruption with A’s tail and silence in B’s interval. Test simultaneous and near-simultaneous starts, both orders of A and B, repeated labels for one speaker, unsorted records, missing timestamps, recurring speakers and final padding. Verify that sentences sharing a frame stay in onset order, the prefix and intervals cover every source frame exactly once, and the splits share no sources. Recover the original words from saved sentence ranges.

**Implementation notes** — 2026-12-30. The first audits from `df2b7b2` used schema 1. Their run keys were `e3d0987add83` (seed 0, `runs/s04/verified`) and `5ece110afc6f` (seed 2, `runs/s04/proposal`). The original CPU suite passed 68 tests. The wheel in `runs/s04/wheel-uxg3pB/` retained PyTorch as the only unconditional dependency.

2026-12-31. Revised `877676d` and §4 after review. The [reader and mixer](../../scripts/open_yap.py), [sentence alignment](../../scripts/open_yap_timeline.py) and [audit command](../../scripts/prepare_open_yap.py) now produce schema 2. The [guide](../experiments.md#prepare-open-yap-conversations) covers the checks, [synthetic timeline](../examples/open_yap/timeline.json) and restart procedure. S04 aligns sentences to frames. S05 interleaves the labeled text and audio. R02 freezes the reviewed inputs and materializes the full dataset.

Audited delivery v2.0, transcript schema 1.1, on Local with one CPU thread and CUDA hidden. Both commands read metadata and FLAC headers only. The delivery fingerprint starts with `3429927f6794`. All 1,602 conversations were complete recordings. One empty summary excluded its source. The remaining 1,601 sources included 239 speakers, 190 of them recurring, in 32 connected components.

```bash
python -m scripts.prepare_open_yap runs/s04/review/seed-0 --seed 0
python -m scripts.prepare_open_yap runs/s04/review/seed-2 --seed 2
```

| Seed | Run key prefix | Manifest prefix | Training sources / hours | Validation sources / hours | Validation speakers / distinct summaries | Shared sources / speakers |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `a31a949884cb` | `85048e52f72b` | 1,513 / 948.822 | 88 / 49.914 | 28 / 88 | 0 / 0 |
| 2 | `123a5bd333fa` | `a0a06b803d39` | 1,477 / 948.791 | 124 / 49.944 | 32 / 124 | 0 / 0 |

**Test results** — 2026-12-31. Local Python 3.12.13, one CPU thread, zero GPUs. Both Ruff checks and `python -m pip check` passed. [`python -m pytest`](../../runs/s04/review/default.log) passed 70 tests including 19 [delivery](../../scripts/tests/test_open_yap.py) and [timeline](../../scripts/tests/test_open_yap_timeline.py) checks. The §4 interruption retained intervals [4500, 4525) and [4525, 4560). The fixtures verified uninterrupted mixing across read blocks, grouped starts, the published synthetic timeline and recovery of the original word indices. The unrelated integration suite, GPU checks and other Python versions did not run.

The new audits reproduced all source assignments, per-source counts and exclusions from their respective schema 1 manifests. All 1,601 timeline and word fingerprints match across the two revised runs. See [the comparison](../../runs/s04/review/parity.log). Full audio materialization and content checksums remain for R02.

**Review settlements** — Syntok initially placed boundaries inside 82 conversations’ timed words. Equal-length stand-ins for 500 numbered placeholders during splitting preserved all original text and offsets and resolved these exclusions. Of 9,941,710 timed words including 52,158 fillers, 1,442,024 (14.50%) had terminal punctuation.

The 1,439,088 sentences begin at 1,414,555 distinct frame boundaries across 26,966,647 frames. A single sentence starts at 1,390,039 of those boundaries (98.27%). Two sentences start at 24,499 boundaries and three at 17. Keep the 402 same-speaker cases for R02 inspection. A transcript check found that 400 begin with a single-word sentence and 136 have overlapping timestamps for successive words from that speaker. Check the recordings before attributing these to transcription errors.

Use seed 2 as the R02 proposal. Its validation duration is 5.0008% of eligible audio, and it allows 100 distinct R07 summaries. Seed 0 also meets the duration target and would require summary reuse. Neither split is frozen.

### S05 Compile examples and define the vocabulary

**Requires** S02, S04  ·  **Spec** §3 “Vocabulary & LM Head Extension” and §4 prompts and windowing

Share the offline example format, tokenizer manifest and collator across arms. Before windowing, use S04's [`sentence_groups()`](../../scripts/open_yap_timeline.py) to pair each labeled sentence with its audio segment. If several sentences start at the same frame, write them in onset order, separated by spaces, before the shared `<|begin_audio|>` marker. Keep every speaker label, even when the speaker repeats. Sentences starting on different frames retain separate audio segments even when speech overlaps.

1. **Tokenizer.** Load S01’s fast Base tokenizer without a chat template. Regenerate the manifest per model size and check IDs against its config. Register `<|begin_audio|>`, `<|audio|>`, `<|end_audio|>`, `<|enrollment|>`, `<|summary|>` and `<|end_header|>` as atomic special tokens. Fix whitespace and speaker labels. Protect controls from literal transcript content.
2. **Vocabulary.** Record exact IDs, text validity mask, padding ID, original rows, holes and spare IDs repurposed as controls. Set `N_text` to the exclusive upper bound covering original rows and added controls. Append 1,600 contiguous acoustic rows for M1, 16,128 for M2 and none for M3. Round total rows up to a multiple of 128. Save the mapping from local indices to global rows. Keep acoustic IDs internal and mask unused, padding and alignment rows throughout.
3. **Windows.** Encode each mixture once on S04’s timeline. In both splits, take body frames `[s, min(s + 4500, N))` for source length N. Start at s=0 and advance by 3,600 frames until a window reaches N. This gives 10 minutes with 2 minutes (900 frames) of overlap. Keep a shorter final window only if it adds targets. Never pack windows together.
4. **Enrollment.** For each teacher-forced example, deterministically select an isolated Open Yap clip from speaker A and another from speaker B. Stay within the split and outside the target window. The proposed length is 10 s of speech-rich audio per voice. Encode each separately. Keep both out of the target and log offsets, exclusions and unusable examples.
5. **Prefix.** Prepend enrollment A, enrollment B, the unchanged source summary and `<|end_header|>`, in order. During serialization, use sentence metadata to set `first_supervised_index` to the first token of the first body speaker label (A or B). Never search by literal ID or string. Windows without a body label have zero supervised targets. Log them and exclude them from loss.
6. **Storage.** Save token IDs, valid length, header end, supervision start, source frame bounds, frame positions and aligned payload references. Store continuous frames once, M1 indices as uint8 and later M2 indices as uint16 or wider. Promote indices to long in PyTorch. Share window IDs across arms. Keep conditioning audio visible to attention and exclude padding from attention and supervision.
7. **Context.** Measure full sequence lengths, including enrollments, summary, text and controls. Report the distribution, maximum and overflows to S16. Preserve windows and aligned labels when budgeting context.

**Frame cuts**

| Boundary | What to keep |
| --- | --- |
| Audio segment starts in the window | The labeled sentence and any others sharing its start, followed by one begin marker. |
| Window starts mid-segment | Only the in-window audio tail and its natural end marker if reached. Omit earlier text. |
| Window ends mid-segment | Stop at the last included frame. Never extend the cut or invent a stop. |
| Natural end coincides with the cut | Keep the end marker. |

**Acceptance.**

- Round-trip tokenizer, offsets and shards. Verify exact text, controls, payload alignment, enrollment mapping and disjoint enrollment windows.
- For 8,100 frames, expect only `[0, 4500)` and `[3600, 8100)`, with 900 shared frame IDs and unchanged summary. Test a shorter tail that adds targets.
- Serialize the [synthetic timeline](../examples/open_yap/timeline.json). Expect `B: Yeah. A: Uh-huh.` with seven frames, then `A: No. A: No.` with six. Verify one begin marker and one end marker per complete audio segment, no empty segment between labels and no repeated frames. Test both A starting before B and B starting before A within a frame. Also test an exact tie and a triple.
- Cover a spare ID, a short source, an over-budget example, and cuts inside and between segments. A cut at a shared start keeps all labels together. Only genuine end markers survive. Speaker names in summaries or dialogue must never shift supervision.

**Record** — [Pending](#stage-record).

### S06 Adapt Qwen3 and connect M1 inputs

**Requires** S05  ·  **Spec** §3

1. **Backbone.** Keep one attributed adaptation under `scripts/` with minimal arm-specific code. Reuse the installed `Qwen3Model`, subclass where practical and import unchanged attention, RoPE, decoder layers and cache utilities. Copy only the definitions that need changes from the pinned [Qwen3 modeling source](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py). Retain copyright, Apache-2.0 license and required notices. Identify modified definitions and record upstream path, commit and changes. Use [codec_qwen3.py](https://github.com/AbrahamSanders/realtime-speech-separation/blob/main/src/realtime_speech_separation/codec_qwen3.py) only for structure. Its one-ID-per-frame dispatch does not apply.
2. **Weights.** Match S01’s checkpoint to S05’s tokenizer. Read dimensions, vocabulary and tying from config. If tied, clone initialized output weights and untie before resizing. Otherwise preserve both matrices. Keep one flat embedding table and one flat output matrix with distinct storage after resize and reload. Preserve original token values, initialize controls identically across arms and document how all new rows are initialized.
3. **Inputs.** Build `inputs_embeds` from text/control lookups and aligned frame payloads, including enrollments. For M1, dequantize each frame with S02 and replace its placeholder embedding with the output of `Linear(64,d_model)`. Pass embeddings and attention mask without raw `input_ids`. Expose the final normalized hidden state for M3.
4. **Outputs.** After S07’s single causal shift, group supervised states by next target. Skip targets before S05’s supervision start and all padding. In `forward()`, apply `torch.nn.functional.linear` to the required `lm_head.weight` rows. Preserve all valid alternatives without materializing `[B,T,vocab_size]` training logits.
5. **FSDP.** The root owns `lm_head`. Wrap `Qwen3DecoderLayer` blocks via S08’s external config. Take fresh weight views inside the owner’s forward pass. Never cache slices or wrap the head separately. Selecting rows saves projection work, though FSDP may still gather the full head.

| Next target | Required outputs |
| --- | --- |
| Text or control in text mode | Text/control region with validity mask |
| Every audio decision | Two continue/stop rows for control CE |
| Continuing frame only | Add the full acoustic block (1,600 rows for M1 or 16,128 for M2) or the M3 sampler |

**Acceptance.** Test tied and untied initialization. Verify unchanged text logits, separate storage after reload and independent input/output edits. On 0.6B Base, check embeddings at every text, enrollment and body position, including a leading partial segment. Verify gradients to text embeddings, controls, projector and backbone. S07 checks dense parity and S16 checks sharding.

**Record** — [Pending](#stage-record).

### S07 Implement masking and M1 objectives

**Requires** S06  ·  **Spec** §3 loss table and equations

1. **Supervision.** Apply `first_supervised_index` to **targets** before shifting once. State j−1 predicts the first label at j. Mask earlier targets from all losses, including any initial audio tail and its natural end marker. Keep real prefix positions visible to attention and exclude padding. From j onward, supervise every valid occurrence in both splits, including repeats across overlapping windows.
2. **Teacher forcing.** Start in text mode and follow ground truth without sampling. Normalize over permitted text and task controls, including begin-audio. Exclude prompt-only controls, frame/end markers, padding, unused rows and early termination. In audio mode, compute binary CE over frame versus end. Only frame targets activate acoustic loss. End returns to text.
3. **M1.** Reshape `[N_text,N_text+1600)` into 64 blocks of 25. Compute CE + 0.5 × normalized discrete CRPS per channel. Average over channels, then valid frames. Disable optional input jitter (±1 on about 10% of channels) for the main run. A separate experiment could test whether perturbing input indices while keeping targets fixed improves robustness to both encoder sampling variance and accumulated autoregressive errors. Compare jitter with the index displacements measured in S03 before interpreting its effect.
4. **CRPS.** Weight each of 24 intervals by its adjacent reconstruction gap divided by total span. For k=0…23, square the difference between cumulative probability through k and the indicator `target ≤ k`. Use FP32 for probabilities, cumulative sums and reductions.
5. **Reduction.** Return differentiable sums and counts per loss. Report unweighted CE, CRPS and per-head totals separately. Normalize text, control and acoustic terms independently. Start both outer weights at 1.0 across arms. Absent components contribute finite zero.

**Acceptance.**

- One complete three-frame block gives 1 begin prediction, 4 control targets and 3 × 64 acoustic labels, whether one or several sentences share that start. Supervise every label and sentence as text, beginning with the first label after the header or a prepended audio tail and end marker. Extra labels add no control or acoustic targets.
- Verify that a target can count in both overlapping windows and that no future target leaks into its predictor. Test no-label windows, adjacent segments, fully masked components and huge invalid logits.
- CRPS weights sum to one. A perfect point mass scores zero. Moving mass farther away at fixed target probability costs more.
- Compare losses and gradients for dense versus selected rows and padded versus unpadded inputs with identical valid targets.

**Record** — [Pending](#stage-record).

### S08 Integrate Trainer and validation metrics

**Requires** S07  ·  **Spec** §4 “Training Metrics”

1. **Training.** Use [Hugging Face Trainer](https://huggingface.co/docs/transformers/en/main_classes/trainer) and `TrainingArguments` for the shared LM entry point. Preserve custom collator fields. Reuse PyTorch AdamW, the Transformers scheduler and Trainer’s data distribution, gradient synchronization, evaluation gathering, checkpointing and resume. Apply the same Trainer and launch conventions to S09.
2. **Launch.** Store separate DDP and [FSDP](https://huggingface.co/docs/accelerate/en/usage_guides/fsdp) Accelerate YAML files in `scripts/configs/`. For LM FSDP use `TRANSFORMER_BASED_WRAP` on `Qwen3DecoderLayer` with S06’s root-owned head. Launch via `accelerate launch --config_file <config.yaml> <training-script> …`. Keep `Accelerator` construction, distributed preparation, sharding and collectives out of the training script.
3. **Updates.** Share example order and update schedule across arms. Average each loss (text, control, acoustic) over **its own valid count** across the effective batch. Check the pinned Trainer’s `num_items_in_batch` and `average_tokens_across_devices`. A single token count cannot represent all three denominators. Start with built-in handling. If parity fails, document the discrepancy and use the smallest batching or loss hook needed. Preserve automatic synchronization and scale accumulation once.
4. **Validation.** At fixed intervals and both epoch ends, let Trainer gather compact per-example sums, counts and per-head statistics. In `compute_metrics`, aggregate corpus totals directly. Count each window once, excluding padded replicas and retaining supervised repeats across distinct windows. Avoid full logits and averages of batch means.
5. **Priors.** Before windowing, fit one unconditional histogram per M1 channel or M2 group. Count each valid training conversation frame once by source and frame index. Exclude enrollment copies and validation data. Default to add-0.5 smoothing per bin. Save counts, representation hash and fixed held-out denominator.
6. **Reporting.** Score model and fixed priors on identical supervised validation frame occurrences. Use CE in nats for `RIG = 1 − Σ CE_model,g / Σ CE_ref,g`. Exclude controls, CRPS and class weighting. Report mean CE per head and `Σ CE_g / ln(2)` bits/frame. Omit RIG for M3.
7. **History and resume.** Log global step, exposure, learning rate, gradient norm and per-step loss components. Plot validation components and discrete RIG by step. Save model, optimizer, scheduler, RNG, sampler position and representation metadata. Separate resumable shards from consolidated exports.

**Acceptance.**

- Overfit a tiny fixture. Compare a full-batch update with one accumulated over uneven microbatches, including a missing component and partial final update. Verify all three denominators and per-example coverage. Compare corpus metrics to direct sums. S16 repeats this across ranks.
- Exercise every checkpoint trigger in a short two-epoch run. Match the next update after resume to uninterrupted training.
- Matching smoothed priors gives RIG zero. Unseen labels stay finite. Changing only CRPS leaves RIG unchanged. On overlapping windows, verify stride-invariant priors and identical supervised occurrences on both sides of RIG.

**Record** — [Pending](#stage-record).

### S09 Train and freeze a grouped FSQ bottleneck

**Requires** S05, S08  ·  **Spec** §4 “Baselines”

1. **Bottleneck.** Place [lucidrains’ FSQ](https://github.com/lucidrains/vector-quantize-pytorch#finite-scalar-quantization) between learned affine 64→32 and 32→64 maps. Split 32 coordinates into eight contiguous groups of four. Fold groups into the batch for one vectorized `FSQ` at levels [8,7,6,6], then restore group order. Use library tanh bounding, straight-through gradients, packing and `indices_to_codes`. Disable extra projections, noise and residual stages. Record version and even-level conventions.
2. **Fit.** Use S08’s Trainer setup on native training latents with encoder and main decoder frozen. The proposed objective is unnormalized latent reconstruction MSE over valid coordinates. Track group usage and saturation. Measure frozen-decoder SI-SDR on a held-out diagnostic subset. Start AdamW at 1e−3 and evaluate once per epoch.
3. **Selection.** Retain the fit with the lowest validation MSE. The proposed rule stops after five checks without a relative improvement of at least 0.1%. Inspect the curve and decoded audio metrics before declaring convergence. Elapsed time alone is insufficient.
4. **Freeze.** Before LM training, freeze both maps. Save weights, settings, group order and the package’s 2,016 × 4 coordinate table. Include the bundle hash in all M2 caches. R03 performs the full fit.

**Acceptance.** Enumerate 2,016 unique codes. Check lookup against forward values and group order against a fixture that processes groups independently. Verify gradients through rounding into both maps, decreasing toy reconstruction loss, frozen codec weights and identical codes after reload.

**Record** — [Pending](#stage-record).

### S10 Connect M2 to the language model

**Requires** S09  ·  **Spec** §§3–4 on M2 inputs, loss and folding

1. **Encoding.** Precompute eight local IDs per source frame with S09’s frozen bottleneck. Fit S08’s group priors before slicing S05 windows. Encode enrollments separately.
2. **Inputs.** Reconstruct 32 grouped coordinates for `Linear(32,d_model)`. Use the 32→64 map only for codec decoding. Keep the bottleneck frozen during LM training.
3. **Loss.** Reshape 16,128 rows into eight 2,016-way categorical distributions. Average CE over groups, then valid frames. Omit the ordinal term. Reuse text/control masks, training and S08 validation with M2 priors.

**Acceptance.** Check first and last IDs, group offsets, hand-computed CE and baseline RIG. Verify that the bottleneck receives no gradients. Compare direct and cached embedding and decoder inputs. Run and reload a tiny Trainer update. Match M1 exactly on example IDs, text, frame positions, supervision starts, valid counts and optimizer-step schedule.

**Record** — [Pending](#stage-record).

### S11 Implement the M3 continuous sampler

**Requires** S08  ·  **Spec** §4  ·  [CALM, Appendix A, equations 4–6 and Tables 10 and 14](https://arxiv.org/pdf/2509.06926)

1. **Normalization.** Fit channel means and SDs on unique valid training conversation frames before windowing. Exclude enrollment copies and validation. Floor near-zero SDs and save statistics. Standardize prompt and body frames before `Linear(64,d_model)`. Use normalized 64D targets and the original text/control head without acoustic rows.
2. **Sampler.** Use CALM’s TTS dimensions. Condition a six-layer, width-512 SiLU-gated MLP on the preceding final Qwen3 state, noisy latent and both times. Document conditioning projection and time embedding. Use `f(x,t,s) = x + (s−t) F(x,t,s)` with conditioning implicit. The proposed interpolation `x_t = (1−t)x_0 + tε` places data at t=0, with standard Gaussian ε, uniform t in [0,1] and uniform s in [0,t].
3. **Draws.** Reuse each supervised frame’s conditioning state for eight independent head draws (CALM, Table 14) without extra transformer passes. Allocate six to flow matching and two to LSD (75/25). Chunk draws if needed and fix evaluation draws by window and frame.
4. **Loss.** For flow matching, compare the diagonal field at t with ε−x₀. For LSD, differentiate f with respect to s at fixed x_t and t. Compare this derivative with the detached target field at the mapped point and times (s,s). Use [torch.func.jvp](https://docs.pytorch.org/docs/stable/generated/torch.func.jvp.html) or a verified equivalent. Preserve derivative-branch gradients to the head and backbone. Apply the learned log-weight w(t,s) from equations 5–6, `exp(−w) ‖residual‖² + w`. Sum branch means and log each.
5. **Inference.** Evaluate `f(ε,1,0)` once. Feed back the normalized sample and invert normalization for the codec. Omit CFG, extra acoustic transformers and separate teacher training.

**Acceptance.** Check normalization inversion, `f(x,t,t)=x`, constant-field endpoint sign, the s derivative against FP64 finite differences, detached targets, finite conditioning gradients and draw counts. Run a tiny training job, reload and test fixed-noise inference. Verify that training-only weighting parameters can be removed. Expect one sampler call per continuing frame and none on stop.

**Record** — [Pending](#stage-record).

### S12 Export and count deployable models

**Requires** S08, S10, S11  ·  **Spec** §3 folding and §4 baselines and size metrics

Consolidate any shards and export separate deployment bundles without altering training checkpoints. For M1 and M2, fold the trained input maps in FP32, then cast once to deployment precision. Preserve other embeddings and the full untied output matrix.

| Arm | Embedding row | Folded value |
| --- | --- | --- |
| M1 | `N_text + 25i + k` | `v[i,k] W[:,i] + b/64` |
| M2 | `N_text + 2016g + k` | `W[:,4g:4g+4] q[k] + b/8` using S09’s four-coordinate lookup |

1. **M1 and M2.** Export stock Transformers `Qwen3ForCausalLM` with standard config, tokenizer and weights. Remove the training input projector and avoid custom imports or automatic retying. Retain external layout, sampling and codec metadata, M1 scales, M2 FSQ lookup and 32→64 decoder map. Keep the M2 down-map for raw enrollment encoding.
2. **M3.** Save and reload the exact trained backbone, text/control head, continuous input map, sampler weights and statistics.
3. **Inventory.** Count parameters by component and trainable/frozen status for training, full deployment including enrollment and any generation-only subset. Count shared storage once. Include padded and untied rows. List fixed tables and statistics separately as buffers.

**Acceptance.**

- Compare summed rows to direct projections on random, zero, endpoint and mixed-group frames. Apply S02’s FP32 tolerances, then measure BF16 errors. Check text/control rows, unchanged head and next logits after a mixed prefix.
- Load M1/M2 in a clean stock Transformers process and check for missing or unexpected keys. Verify fixed-noise M3 output.
- Reconcile counts with loaded tensors and removed modules. Removing the input affine map alone drops d_model × (input width + 1) parameters per fold.

**Record** — [Pending](#stage-record).

### S13 Generate streaming conversations in batches

**Requires** S12  ·  **Spec** §§3–4 on inference

Use one cached PyTorch/Transformers loop for paired BF16 generation at B=1 and 16. Support single-position cached inputs and full next-token logits.

Follow the [Open Yap data-use rules](../specs/zfsq_training_free_sq_spec.md#open-yap-data-use) for every generation run, including tests and demos. Check prompt sources before prefill.

1. **Prefill.** Left-pad each complete prompt (both enrollments, summary and `<|end_header|>`). Align payloads and mask padding. Compute `position_ids` as `attention_mask.long().cumsum(-1) - 1` with pad entries set to zero. Start each codec decoder with an empty cache after prefill.
2. **Batch state.** Advance each active sequence one position from its true prefix length, independently of the physical KV slot. Track mode, KV state, random stream, frame count and codec cache per sequence. Preserve the batch dimension at B=1. Mask finished slots in place without refilling.
3. **Text.** Sample valid tokens with temperature and top-p. Begin-audio enters audio mode. Configure categorical audio sampling separately.
4. **Audio.** Choose greedily **only between frame and end**. On end, emit no waveform and use the end embedding if continuing. On frame, reuse the same state for independent temperature/top-p draws per M1 channel or M2 group, or one Gaussian-noise M3 evaluation. Feed summed folded rows or the projected M3 sample directly into the next position without a marker pass.
5. **Decoding.** Immediately decode each 64D frame to exactly 3,200 samples without crossfade or overlap-add. Advance the sequence’s cache only on emitted frames and retain it across text and markers. Batch active decoders only after proving equivalence.
6. **Stopping.** At 2,250 generated frames, continue through the next end-audio. Retain all the final segment’s sentences and waveform. Stop before more text. Record IDs, raw text with boundaries, audio, frame counts, stop reasons, seeds and model fingerprints. Mark context exhaustion, runaway text, missing end markers and nonfinite samples incomplete.

**Acceptance.**

- Use synthetic fixtures to verify that an Open Yap text summary with authorized external enrollments passes. Reject prompts marked as using Open Yap audio for either enrollment or as prior spoken context.
- Use scripted logits to test immediate stop, repeated switches, unequal prompt lengths and staggered finishes at and above 2,250 frames. Verify one LM position per frame, exact sample counts, no extra decoder steps, no extra sentence, no cross-sequence leakage and no output after completion.
- Test seeded text and acoustic sampling independently, including top-p filtering and greedy tie handling. Each prompt’s first real token starts at position zero. Match left-padded batched and cached predictions to individual unpadded full-prefix predictions.
- Check context capacity for prompt, text, 2,250 frames and the final segment. S16 tests both real batch sizes.

**Record** — [Pending](#stage-record).

### S14 Score generated conversations

**Requires** S05  ·  **Spec** §4 “Inference Metrics,” items 1–4

Use a recording manifest to score fixtures before training. Pin revisions, resampling, normalization, failure handling and aggregation. A failure on one metric leaves other scores intact. Use population SD throughout. Preserve the 24 kHz original and use a 16 kHz mono copy for all audio scorers.

**Diarization**

Use [nvidia/Nemotron-3-Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization) (September 23, 2026), pending a smoke test. The model card and [Transformers 5.27 documentation](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/nemotron3_diarization) describe local loading with `AutoProcessor` and `AutoModelForAudioFrameClassification`, offline and cached chunked processing, and up to eight speaker channels.

1. For long recordings, prefer cached chunks. Pin the mode, keep speaker cache through final flush and count lookahead once. Apply the processor’s `extract_speaker_dict` to the complete frame sequence and save postprocessing settings. For raw logits, apply per-speaker sigmoid once. Preserve simultaneous activity without forcing two speakers or taking argmax across channels.
2. Merge overlapping intervals per speaker and split at every start and end. Distinguish silence, single speech and overlap. Save maximal contiguous single-speaker spans, splitting on identity changes. Use half-open sample ranges on the original clock.

**Enrollment speaker similarity**

Load [ReDimNet2](https://github.com/PalabraAI/redimnet2) in eval mode via `torch.hub` from `PalabraAI/redimnet2`, entry `redimnet2`, with `model_name="b6"`, `train_type="lm"`, `dataset="vb2+vox2_v0"` and `pretrained=True`. Pin repository revision and checkpoint hash.

1. Concatenate single-speaker spans chronologically per identity. Require at least 1 s total per track. Resample the original enrollments to 16 kHz mono. Use the same extraction and pooling for enrollments and tracks.
2. For N samples, split into `K = ceil(N / 96000)` nonoverlapping chunks at `floor(i × N / K)` for i=0…K. L2-normalize each chunk embedding, average and L2-normalize again. Require finite nonzero vectors. The 6 s cap follows the [paper’s VoxCeleb2 recipe](https://arxiv.org/pdf/2603.11841) (2 s training crops, 6 s fine-tuning crops). Durations for this mixture remain unconfirmed.
3. With exactly two usable tracks and two valid enrollments, compute all four cosines. Assign the largest cell first, then the remaining pair. Break ties by stable index. Pool both assigned scores across valid conversations for mean and SD. Count recordings by usable tracks (zero, one, two or more than two). Count and log duration rejections and embedding failures separately. Never select a pair from extra tracks.

**Predicted speech naturalness**

Apply [UTMOSv2](https://github.com/sarulab-speech/UTMOSv2) to **contiguous spans before concatenation**, regardless of similarity eligibility.

1. **Eligibility.** Keep spans **strictly longer than 3 s** (more than 48,000 samples) to avoid repeat-padding at exactly 3 s. Before splitting, divide eligible span count and duration by the corresponding totals for all single-speaker spans. Save both numerators and denominators per recording and pool totals per system. Mark zero denominators undefined. Report excluded short turns and backchannels. Random crops need not cover every eligible sample.
2. **Segmentation.** Use `K = ceil(N / 160000)` and the same boundary rule as for similarity. Keep all K segments, each longer than 3 s and at most 10 s. Never bridge silence, identity changes or overlap.
3. **Prediction.** Pin `fusion_stage3`, `predict_dataset="sarulab"` and `remove_silent_section=False`. Use [all five folds and five repetitions per fold](https://github.com/sarulab-speech/UTMOSv2/blob/main/docs/inference.md). Share a reproducible seed schedule across systems and advance draws between repetitions. Verify repetition behavior and random crops (3 s SSL, 1.4 s spectrogram). Crops may overlap. Average 25 predictions per segment. Report unweighted mean and SD across segment scores. Save bounds, counts, scores and failures.

**Language metrics**

Use the full dialogue for both metrics without diarization cuts.

| Metric | Procedure | Aggregation |
| --- | --- | --- |
| Dialogue perplexity | Strip prompt, frames and controls from generated tokens. Keep turn labels and sentence order. Use a fixed external base LM (proposed [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base)) without a chat template. Score each eligible next token once, sliding context as needed. | Exponentiate mean token NLL per conversation. Report mean and SD across conversations. Flag empty text and repetition. |
| Corpus WER | Transcribe the full recording with [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) via Transformers, English, greedy, `transcript_mode="verbatim"`. Rejoin chunks by `audio_chunk_index`. Use generated text as reference. Remove structural labels and controls, normalize both strings identically and count edits with jiwer. Preserve fillers and repetitions. | Sum S, D, I and reference words across recordings. Divide total edits by total reference words. Count insertions on empty references and flag a zero corpus denominator as undefined. |

**Proposed WER normalization.** Apply Unicode NFKC, fold case and standardize apostrophes. Treat punctuation as word boundaries, preserve internal apostrophes and collapse whitespace.

**Acceptance.** Run fixtures before testing real scorers.

- **Diarization and similarity.** Subtract overlap. Test zero through three speakers. Apply the 1 s threshold after concatenation. Check that a 10 s enrollment gives two 5 s chunks and verify pooling by hand. The matrix `[[0.90,0.89],[0.88,0.10]]` must yield 0.90 and 0.10.
- **Naturalness.** Ten seconds of disjoint speech in spans ≤3 s yields no score. Test 48,000 and 48,001 samples, 10 s and just over. Expect 11 s → two 5.5 s segments, 21 s → three 7 s segments and 30 s → three scores. Verify sample conservation, no gaps or overlap inside segments, 25 predictions per segment, repeatability, both coverage ratios, failures and empty denominators.
- **Language.** Check perplexity against known logits. Use unequal lengths where mean per-file WER differs from corpus WER.
- **Real audio.** On authorized audio longer than 35 s, check final ASR chunk, diarizer bounds, simultaneous speakers, valid embeddings and finite naturalness estimates.

**Record** — [Pending](#stage-record).

### S15 Measure throughput and check reporting

**Requires** S08, S12, S13, S14  ·  **Spec** §4, all six inference metrics

Make timing and reporting repeatable from saved manifests.

1. **Timing.** Match machine, GPU count, kernels, software, BF16 policy and backend. Document FP32 operations. Warm up first. Synchronize before and after timing. Measure wall time from prompt prefill through the last decoded samples, including text, decisions, sampling, feedback and codec work. Exclude checkpoint loading, offline scoring and file writes.
2. **Batches.** At B=1 and 16, keep fixed batches without refilling. Sum actual frames F from completed sequences, including final overruns. For full batches taking T seconds, report aggregate frames/s = F/T and RTF = T/(F/7.5). Report per-stream completion latency and, if useful, each stream’s elapsed time divided by audio duration. Never label partial batches B=16.
3. **Prompts.** The proposed timing subset uses the same 96 of 100 prompts in order for 96 singles and six full batches. Use all 100 for quality. Save sample sizes, raw timings, failures, mean and population SD across batches per size. Separate GGUF timings.
4. **Reporting.** Join histories, parameter inventories, timings and quality by arm, checkpoint and prompt ID. Use consistent units and count missing data. Include M2 pretraining exposure and compute. Preserve S14’s counts for usable tracks, original spans, eligible duration, scored segments and failures. Give each segment equal weight in the naturalness score.

**Acceptance.** For 16 × 2,250 frames in 60 s, recover 600 aggregate frames/s and RTF 0.0125. Test unequal durations, failed sequences and a remainder of four. Match synthetic report sums, counts and SDs to direct calculations. Reject mismatched prompt sets or precision modes. Splitting a long span must change segment count while preserving both eligibility ratios.

**Record** — [Pending](#stage-record).

### S16 Qualify distributed training and inference

**Requires** S15  ·  [Execution environments and handoffs](#execution-environments-and-handoffs)

Use small authorized fixtures with the main 1.7B Base model shapes.

1. **EmpireAI Beta launch.** Prepare `beta_test` and production templates in `scripts/slurm/`. Check GPU discovery, limits, paths and staged fingerprints. Include startup checks, short overfit and export per arm, logs, checkpoint destinations and resume commands. Use S08’s external configs with `accelerate launch --config_file …`. For multiple nodes, launch once per node with correct machine rank, rendezvous address and total process count.
2. **Distributed parity.** On `beta_test`, match a two-rank Trainer update and validation to S08’s single-process reference with identical examples and controlled randomness. Test DDP and FSDP with unequal counts, one rank missing a component and a partial final update. Include S06’s root-owned head under FSDP. Compare gradients or updates on text, binary control and acoustic rows to a small dense reference. Verify save, resume, consolidation and example coverage.
3. **Production configuration.** Check unused branches, activation checkpointing, finite BF16 gradients and distributed validation across arms. Verify derivative support for M3. Test the separate M2 fit launch on a small fixture. Request the short-run exports and evidence by SFTP.
4. **Local inference.** Verify returned checkpoints, S12 export parity, prefill and generation at B=1 and 16. Check codec cache continuity and memory at five-minute lengths. Force a long trace if the short overfit cannot sustain conversation. Record peak memory, timings and feasible batch and accumulation settings separately for training and inference.

**Shared recipe.** Choose a common context budget from S05 lengths. Allow 4,500 body frames plus the full header, text and controls. Check R02’s full distribution and maximum as soon as available, before production LM training. Investigate overflows without silently shortening windows. Use the pilot to adjust proposed defaults across arms. Exclude final prompts from tuning, then freeze the recipe.

| Setting | Shared recipe |
| --- | --- |
| LM training (proposed) | Full fine-tuning, AdamW (β₁=0.9, β₂=0.95, weight decay 0.01), 16 examples per global update |
| Schedule (proposed) | Peak LR 2×10⁻⁵, 3% warmup, cosine decay, gradient norm cap 1.0 |
| Validation | Ten evenly spaced points per epoch, including epoch end |
| Text sampling (proposed) | Temperature 0.8, top-p 0.95 |
| Categorical audio (proposed) | Temperature 1.0, top-p 1.0 |
| M3 | Standard Gaussian noise |

**Acceptance.** Record launch and restart commands, configs, discrepancies and tolerances, throughput, memory, software and hardware. Rule out doubled accumulation scaling and duplicate window IDs per validation pass. Document passing modes per arm, FSDP head-row parity and verified return to Local. Qualification requires run evidence. If infrastructure is unavailable, identify untested checks and continue independent work.

**Record** — [Pending](#stage-record).

## Main experiments

### R01 Run the AudioSet study

**Requires** S03  ·  **Spec** §§1–2 and §4 “Quantizer Validation”

Use the [S03 sweep](#s03-build-the-reconstruction-sweep) to sample the full study, verify decoded quotas and freeze the manifest and calibration sets. Save completed results in the R01 directory under `runs/`. On resume, verify the run inputs and score only missing combinations. Verify the combined score rows before building domain tables and curves. See the [revised pilot](#revised-pilot) for the two-GPU estimate.

**Acceptance.** Account for 10 h each of speech, music and environmental audio, all 62 levels and all 42 distinct S03 conditions. Expect 2,604 main and six sampled scores per recording. Report sampled diagnostics separately. Report mean, SD, valid counts, exclusions and in-sample flags. Highlight L=25, r=3 and the original r=1 linear reference. Discuss range sensitivity without recalibrating M1. Record Local run IDs, manifest fingerprints and output paths. Verify the preliminary script and plots are unchanged.

**Implementation notes** — 2026-12-30. Started the full study from `c59a3e2` on Local with [`./scripts/run_r01.sh`](../../scripts/run_r01.sh) in tmux. The [run record](../../runs/r01/study/run.json) has key prefix `d0ea0551b608`. The launcher assigns two scoring workers to H200 NVLs 1 and 0 with batch size 12, FP32, seed 0 and two sampled draws. Sampling finished in 502 s and encoding is underway. See [the log](../../runs/r01.log) and [run directory](../../runs/r01/study/).

**Test results** — Verified the run key and [manifest](../../runs/r01/study/manifest.json) fingerprint (prefix `2b2bb00752b2`). The manifest contains 10,906 unique recordings and 23,654 exclusions. Summing the retained lengths gave exactly 864,000,000 samples at 24 kHz (10 h) per domain across 3,640 speech, 3,616 music and 3,650 environmental recordings.

**Review settlements** — Sampling met all three quotas. The saved configuration covers all 62 levels and 42 main conditions. After the run finishes, verify the merged database against 28,399,224 main and 65,436 sampled scores, then review the reports and preliminary artifacts against the acceptance criteria.

### R02 Freeze the main conversation data

**Requires** S05  ·  **Spec** [§4 Open Yap data use](../specs/zfsq_training_free_sq_spec.md#open-yap-data-use)

The authors confirmed same-speaker enrollment for teacher-forced training. Record the full delivery revision and use S05 windows for training and validation losses without generating audio. R02 can proceed independently of the R07 enrollment choice.

1. **Audit.** Follow the [review procedure](../experiments.md#review-the-split). Verify that source assignments reproduce S04's seed 2 proposal. Investigate and document any eligibility changes before freezing the split. Check sample rates and counts, sentence splits, enrollment candidates and summary coverage. Inspect a stratified sample of shared starts, interruptions and poor alignments, including same-speaker collisions. Record durations, exclusions and any speakers shared across splits.
2. **Features.** Materialize continuous features and M1 indices once per source. Fit M1 priors and M3 statistics on unique training frames before windowing. Save source frame IDs and boundaries for R03.
3. **Windows.** Apply S05 to both splits. Freeze ordered window IDs, supervision starts, validation set and training order. Save full sequence length distribution and maximum for S16. Keep evaluation prompt selection reproducible and separate from pilot tuning.
4. **Transfer.** Precompute reusable caches on Local. Create a transfer manifest with relative paths, sizes and hashes for frozen splits, representations, statistics, priors, code, configs and pretrained snapshots. Document path mapping, user SFTP staging and destination verification command. R03 adds learned M2 features.

**Acceptance.**

- Reconcile source hours with selected, excluded and trimmed spans before windowing. Identify full versus sample data. Report unique source frames and supervised frame occurrences separately.
- Verify disjoint sources, prompt/target separation, frame coverage and deterministic shard regeneration. Confirm training priors and M3 statistics exclude validation data and remain invariant to overlap. Sample windows for S05 boundary and S07 mask checks.
- Record shard versions, audit results and cache sizes. Validate the manifest on Local and verify staged files on EmpireAI Beta before the first dependent job.

**Record** — [Pending](#stage-record).

### R03 Fit the final M2 bottleneck and encode groups

**Requires** S09, S10, R02  ·  **Spec** §4 “M2 bottleneck training”  ·  [Beta handoff](#execution-environments-and-handoffs)

1. **Fit.** Check R02 transfer, dependencies and S09 fit on a small `beta_test` fixture. Prepare the production Trainer job with the bottleneck’s external Accelerate config. Fit to convergence on R02 training frames. Record validation diagnostics, decoder policy and compute. Freeze the selected maps and quantizer.
2. **Encode separately.** After fitting, prepare single-GPU `beta_test` jobs with `--qos=test --gres=gpu:1`. Encode source timelines for both splits with S10. Fit group priors on unique training frames before applying R02 windows. Encode enrollments separately. Key resumable shards to the frozen bundle and R02 manifest and stay within the one-hour limit. Keep encoding outside production LM training.

**Acceptance.** Report validation curve, stopping rationale, usage of all eight groups, reconstruction checks and frozen bundle ID. Verify all caches before R05. Match sampled codes to a fresh forward pass and reconcile source IDs, window IDs, supervision starts and counts with R02.

**Record** — [Pending](#stage-record).

### Common procedure for R04, R05 and R06

Run each arm in a fresh session. Complete these checks and the arm-specific checks below.

1. **Launch.** Follow the [Beta handoff](#execution-environments-and-handoffs) and S16 launch and restart recipe. Use R02’s example manifest and identical initial `Qwen/Qwen3-1.7B-Base`, tokenizer and codec revisions. Verify every staged fingerprint. Finish lengthy caching in separate resumable one-GPU `beta_test` jobs. Prepare the SLURM script and external Accelerate config for the user.
2. **Train.** Use the common effective batch and update order for **two full LM epochs**. Save step losses, periodic validation, both epoch-end checkpoints and the last resumable state. Evaluate the full validation split at every checkpoint. Verify one pass over planned window IDs per epoch, distinguishing intended overlap from duplicate windows.
3. **Export.** Consolidate and export the epoch-two model with S12. Verify hashes on Local after the SFTP transfer and test S13 with a fixed authorized prompt. Keep the stage open until export parity is verified.
4. **Report.** Record the exact command, job and checkpoint IDs, retries, exposure per epoch, both epoch endpoints, final metrics and plots, export parity and parameter inventory. Include text CE, binary CE and the arm-specific metrics below.

### R04 Train and export M1

**Requires** S16, R02  ·  [Common procedure](#common-procedure-for-r04-r05-and-r06)

Use S02 scales, L=25, r=3, no jitter and ordinal weight 0.5. Retain early checkpoints and their exact step schedule for X03.

**Acceptance.** Report per-channel CE, normalized CRPS, fixed-prior RIG and bits/frame. Reload the folded checkpoint as vanilla Qwen3. Verify 64-row feedback and frozen codec identity.

**Record** — [Pending](#stage-record).

### R05 Train and export M2

**Requires** S16, R03  ·  [Common procedure](#common-procedure-for-r04-r05-and-r06)

Use R03’s frozen eight-group bottleneck. Record its separate pretraining budget and frozen decoder policy. Keep pretraining steps out of the LM optimizer schedule.

**Acceptance.** Report per-group CE, fixed-prior RIG and bits/frame. Verify the unchanged bottleneck fingerprint, eight-row feedback against direct 32D projection and the learned 64D reconstruction at the decoder input.

**Record** — [Pending](#stage-record).

### R06 Train and export M3

**Requires** S16, R02  ·  [Common procedure](#common-procedure-for-r04-r05-and-r06)

Train S11’s head from scratch using R02 statistics. Count actual head draws separately from backbone exposure.

**Acceptance.** Report flow matching and LSD separately. Verify the 75/25 draw split, fixed-noise reload, single-evaluation sampling, inverse normalization and frozen decoder identity. Omit discrete RIG and categorical bits/frame.

**Record** — [Pending](#stage-record).

### R07 Generate the paired evaluation recordings

**Requires** R04, R05, R06  ·  **Spec** §4 free-running protocol

1. **Select the enrollment dataset (open).** Choose an external corpus that allows its recordings to serve as voice prompts for conversation generation. Exclude Open Yap speakers from the enrollment pool. Record the corpus, revision and basis for permission before freezing the prompt set.
2. **Pair prompts.** Verify all three returned bundles. Freeze a seeded set of 100 prompt IDs with external enrollment pairs, held-out Open Yap text summaries and per-prompt seeds. Prefer distinct summaries. Reuse is acceptable with a different enrollment pair or seed. Record the selection pool and reuse. Share raw prompts and control layout across systems, encoding each in its own representation.
3. **Generate.** Start each conversation from scratch with S13 and frozen S16 settings, defaulting to B=1 for quality. Save full text and uncut mono audio through the final segment. Preserve IDs and seeds on restart. Separate generation failures from recoverable infrastructure errors.

**Acceptance.** Reconcile 100 prompts per arm and 300 outcomes. For each success verify paired inputs, ≥2,250 frames, legal stop, exact sample count, prompt removal and a complete last segment. Investigate invalid or missing recordings. Report actual coverage without silently replacing difficult prompts or claiming partial sets are complete.

**Record** — [Pending](#stage-record).

### R08 Score, benchmark and reconcile the results

**Requires** R01, R07  ·  **Spec** §4 inference metrics

**Start scoring as soon as R07 is ready.** Apply S14 to every recording and run S15’s matched timings at both batch sizes. Only the combined report depends on R01. Combine R01 reconstruction results, R03 pretraining evidence, R04–R06 validation curves and parameter inventories, and free-running scores. Exclude external scorer weights from deployment counts.

**Acceptance.**

- Report all six inference metrics with units, sample counts, failures and appropriate aggregations. Include both epoch endpoints, RIG curves and calibration comparisons.
- Recompute WER from totals. Spot-check greedy assignments, ReDimNet2 pooling, UTMOSv2 segment means and both coverage ratios, perplexity and batch timing against raw evidence.
- Distinguish reconstruction from generation quality. Explain speaker collapse, overlap and ASR effects, repetition and short-turn exclusions from naturalness. Compare whole systems. Avoid attributing gaps solely to independence or ranking fidelity by raw CE.
- Before publishing any Open Yap audio, including codec reconstructions, obtain the authors’ [written consent](../specs/zfsq_training_free_sq_spec.md#open-yap-data-use).
- Resolve discrepancies, link final results and update the global header.

**Record** — [Pending](#stage-record).

## Optional stages

The main results are independent of these extensions. Record unsupported paths and reasons for skipping. Use R04’s training handoff for X03.

### X01 Check GGUF and llama-cpp-python for M1 and M2

**Requires** S13  ·  S12 folded checkpoints

Test single-stream serving separately from matched BF16 benchmarks. Start with test exports and repeat with R04 and R05 weights when available. Pin compatible versions of the upstream [GGUF converter](https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py), llama.cpp and [llama-cpp-python bindings](https://llama-cpp-python.readthedocs.io/en/latest/api-reference/). Check [Qwen3 registration](https://github.com/ggml-org/llama.cpp/blob/master/conversion/qwen.py).

1. **Conversion.** Start at high precision. Verify shapes, distinct input/output weights, control IDs and all acoustic and alignment rows. Inspect rows beyond the tokenizer. If needed, add placeholder token metadata to a conversion-only copy, preserving IDs and text masks.
2. **Decoding.** Inspect `llama_batch_init` with embedding storage or the extended batch API, `llama_decode` and `llama_get_logits_ith`. Test low-level embedding inputs on **successive** steps beyond prefill, explicit positions, persistent KV cache and full raw logits. Supply folded sums from an exported table if needed. Keep tokenization, masking and multi-draw sampling in the application.

**Acceptance.** Replay a fixed mixed text/audio prefix on both backends per arm. Compare logits by region, control margins, feedback and cache position within stated dtype tolerances. Record supported versions or the first failing operation and evidence. Retain S13 as reference on failure. Do not infer batch-16 support from single-stream success.

**Record** — [Pending](#stage-record).

### X02 Check hybrid M3 inference

**Requires** X01  ·  Raw continuous feedback and hidden-state extraction

Keep M3’s trained projector, statistics, conditional sampler and decoder in PyTorch. Obtain the same final post-normalization Qwen3 vector used in training and that step’s text/control decision in one backbone pass. If needed, apply the saved text/control matrix to that vector and count duplicate storage.

**Acceptance.** Compare hidden state, logits and fixed-noise frame with S13 across alternating text and audio. Verify cache continuity and measure transfer overhead. If the binding exposes only pooled vectors or lacks the required state, document the limitation and retain native M3.

**Record** — [Pending](#stage-record).

### X03 Run the short ordinal ablation

**Requires** R04  ·  Subject to available compute

Fix an early exposure point shared with R04. Train ordinal weights 0, 0.25 and 1 from the same initial state and example order. Reuse R04 at 0.5. Follow the main LR schedule through that step without compressing it.

**Acceptance.** Match exposure, validation frames and seeds. Plot CE, CRPS and CE-only RIG for all four weights. Label zero as the categorical baseline and distinguish shortened runs from the main two-epoch comparison.

**Record** — [Pending](#stage-record).
