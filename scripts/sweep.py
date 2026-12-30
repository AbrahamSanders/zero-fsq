"""Measure the effect of quantization on VibeVoice reconstruction quality.

Select AudioSet recordings once. Cache each recording's deterministic latents
and seeded VAE samples (draws), plus the unquantized reconstruction score for
each encoding. Freeze the scale vectors before scoring any comparisons.

A condition specifies a scale source, transform and range multiplier. Together
with a level count it defines a quantization grid. One family compares scale
sources for each transform at r=3. The other compares transforms and ranges
with the saved pink scales. Score their shared conditions once. The main sweep
uses deterministic encodings. Sampled diagnostics reuse each draw at L=25.

Each worker scores whole recordings. For one recording, quantize conditions
individually, then decode a batch of reconstructions together. Subtract the
continuous SI-SDR from the quantized SI-SDR against the same original waveform.
Commit individual scores to SQLite, verify and combine worker rows, then
report mean and population SD by domain. See docs/experiments.md for usage.
"""

import argparse
import json
import multiprocessing
import resource
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch

from scripts import RUNS_DIR, audioset
from scripts.calibrate import load_calibration
from scripts.codec import HOP, SAMPLE_RATE, VibeVoice, load_codec
from scripts.reconstruction import MAIN, POINT, SAMPLED, Condition, quantize
from scripts.records import RunInputs, check_run_directory, fingerprint, load_run, save_run
from scripts.stack import CODEC, experiment_versions
from scripts.sweep_cache import decode_scores, file_hash, prepare_calibration
from scripts.sweep_results import initialize, missing, report
from scripts.sweep_shards import merge, partition, shard_key

DEFAULT_CALIBRATION = RUNS_DIR / "s02/pink"


def _save_json(path: Path, data: dict) -> str:
    """Publish a complete manifest or calibration and return its content fingerprint."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
    return fingerprint(data)


def _read_json(path: Path, expected: str) -> dict:
    """Reject edits to a frozen input before opening the result table."""
    data = json.loads(path.read_text())
    if fingerprint(data) != expected:
        raise ValueError(f"Stale or damaged {path.name}")
    return data


def _batch(
    codec: VibeVoice,
    reference: torch.Tensor,
    item: dict,
    scales: dict[str, torch.Tensor],
    tasks: list[tuple[int, int, Condition]],
    clip: dict,
) -> list[tuple]:
    """Batch only reconstructions of the same recording, reusing the draw's continuous control."""
    mean = item["latents"][0]
    frames, details = [], []
    for draw, level, condition in tasks:
        z = item["latents"][draw]
        scale = scales[condition.source]
        indices, values = quantize(z, scale, condition, level)
        frames.append(values)
        diagnostics = (None, None, None)
        if draw or (level == 25 and condition == POINT):
            # Compare each draw with the deterministic encoding on this same quantization grid.
            baseline, _ = quantize(mean, scale, condition, level)
            displacement = (indices - baseline).abs()
            outside = (z.abs() > 3 * scale).float().mean().item()
            diagnostics = (outside, displacement.float().mean().item(), (displacement > 0).float().mean().item())
        details.append(diagnostics)

    latents = torch.stack(frames)
    scores = decode_scores(codec, latents, reference)
    rows = []
    for (draw, level, condition), score, extra in zip(tasks, scores, details, strict=True):
        control = item["continuous_db"][draw]
        domain = clip["domain"]
        rows.append(
            (
                clip["clip_id"],
                draw,
                level,
                condition.name,
                domain,
                condition.overlaps(domain),
                control,
                score,
                score - control,
                *extra,
            )
        )
    return rows


def _score(
    directory: Path,
    db: sqlite3.Connection,
    codec: VibeVoice,
    clips: list[dict],
    calibration: dict,
    config: dict,
) -> dict:
    """Commit a batch at a time and bound restart lookups and working memory to one clip."""
    scales = {name: torch.tensor(values, dtype=torch.float32) for name, values in calibration["scales"].items()}
    size = config["batch_size"]
    metrics = {"main_seconds": 0.0, "sampled_seconds": 0.0, "new_main": 0, "new_sampled": 0}
    for clip in clips:
        clip_id = clip["clip_id"]
        audio = audioset.read_audio(directory / "audio", clip)
        path = directory / "latents" / f"{clip_id}.pt"
        if file_hash(path) != calibration["latent_sha256"][clip_id]:
            raise ValueError("Stale or damaged latent cache")
        pending = missing(db, clip_id, config["levels"], config["draws"])
        if not pending:
            continue
        item = torch.load(path, map_location="cpu", weights_only=True)
        reference = audio.to(codec.model.device)
        for group, sampled in (("main", False), ("sampled", True)):
            tasks = [task for task in pending if bool(task[0]) == sampled]
            start = perf_counter()
            for offset in range(0, len(tasks), size):
                batch = tasks[offset : offset + size]
                rows = _batch(codec, reference, item, scales, batch, clip)
                with db:
                    db.executemany("INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
            metrics[group + "_seconds"] += perf_counter() - start
            metrics["new_" + group] += len(tasks)

    total = db.execute("SELECT count(*) FROM scores").fetchone()[0]
    expected = len(clips) * (len(config["levels"]) * len(MAIN) + config["draws"] * len(SAMPLED))
    if total != expected:
        raise ValueError(f"Expected {expected} reconstruction rows, found {total}")
    metrics["total"] = total
    return metrics


@torch.inference_mode()
def _worker(
    directory: Path, index: int, clips: list[dict], key: str, calibration: dict, config: dict, gpu: int = 0
) -> dict:
    """Score one deterministic assignment independently. Only this worker writes its database."""
    start = perf_counter()
    device = config["device"]
    if device == "cuda":
        torch.cuda.set_device(gpu)
        torch.cuda.reset_peak_memory_stats()
    codec = load_codec(device=device)
    identity = shard_key(key, index, clips)
    with closing(sqlite3.connect(directory / f"worker-{index}.sqlite")) as db:
        initialize(db, identity, calibration)
        metrics = _score(directory, db, codec, clips, calibration, config)
    metrics.update(
        worker=index,
        key=identity,
        clips=len(clips),
        samples=sum(c["samples"] for c in clips),
        elapsed_seconds=perf_counter() - start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    if device == "cuda":
        metrics.update(gpu=torch.cuda.get_device_name(), peak_cuda_mib=torch.cuda.max_memory_allocated() / 2**20)
    _save_json(directory / f"worker-{index}.json", metrics)
    return metrics


def _parallel(
    directory: Path, groups: list[list[dict]], key: str, calibration: dict, config: dict, merge_only: bool
) -> dict:
    """Spawn one scorer per visible device in use and publish only a verified union."""
    metrics = {"new_main": 0, "new_sampled": 0}
    if not merge_only:
        # Spawn fresh interpreters so workers never inherit the coordinator's CUDA context.
        start = perf_counter()
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(groups), mp_context=context) as pool:
            futures = [
                pool.submit(_worker, directory, i, clips, key, calibration, config, i) for i, clips in enumerate(groups)
            ]
            workers = [future.result() for future in futures]
        metrics["scoring_seconds"] = perf_counter() - start
        metrics["workers"] = workers
        for field in ("new_main", "new_sampled"):
            metrics[field] = sum(worker[field] for worker in workers)
    metrics["total"] = merge(directory, key, groups, calibration, config)
    return metrics


@torch.inference_mode()
def run_sweep(
    output_dir: Path,
    *,
    seconds: float,
    calibration_dir: Path = DEFAULT_CALIBRATION,
    levels: tuple[int, ...] = tuple(range(3, 65)),
    seed: int = 0,
    draws: int = 2,
    batch_size: int = 12,
    device: str = "cpu",
    event_pilot: bool = False,
    workers: int = 1,
    worker: int | None = None,
    prepare_only: bool = False,
    merge_only: bool = False,
) -> dict:
    """Run or resume both comparisons. Seconds are per domain and draws count stochastic encodings."""
    start = perf_counter()
    quota = round(seconds * SAMPLE_RATE)
    if quota < 2 or seed < 0 or batch_size < 1 or draws < 1:
        raise ValueError("Expected positive quota, batch size and draws, and a nonnegative seed")
    if 25 not in levels or len(set(levels)) != len(levels) or not set(levels).issubset(range(3, 65)):
        raise ValueError("Use unique levels in 3..64 including 25")
    if workers < 1 or (worker is not None and not 0 <= worker < workers):
        raise ValueError("Expected a positive worker count and a valid zero-based worker index")
    if sum((worker is not None, prepare_only, merge_only)) > 1:
        raise ValueError("Choose only one execution phase")
    partial = worker is not None or merge_only
    if partial and workers == 1:
        raise ValueError("Independent worker and merge phases require multiple workers")
    quantizer, probe, probe_seed, s02 = load_calibration(calibration_dir)
    software = experiment_versions(sweep=True)
    software.pop("pytest", None)
    software.update(numpy=version("numpy"), pyarrow=version("pyarrow"))
    config = {
        "protocol": 2,
        "sample_rate": SAMPLE_RATE,
        "hop": HOP,
        "quota_samples": quota,
        "levels": sorted(levels),
        "draws": draws,
        "batch_size": batch_size,
        "device": device,
        "workers": workers,
        "main": [g.name for g in MAIN],
        "sampled": [g.name for g in SAMPLED],
        "subset": "unbalanced",
        "split": "train",
        "ontology_roots_v1": audioset.ROOTS,
        "sampling": "event-pilot-v1" if event_pilot else "stream",
        "buffer": None if event_pilot else audioset.BUFFER,
    }
    inputs = RunInputs(
        config=config,
        seeds={"sampling": seed, "vae": seed, "probe": probe_seed},
        data={"repo": audioset.REPO, "revision": audioset.REVISION, "s02": s02},
        models={"codec": CODEC},
        precision="float32",
        software=software,
    )
    directory = check_run_directory(output_dir, inputs)
    if directory == RUNS_DIR:
        raise ValueError("Use a separate directory under runs/")
    hardware = {"device": device, "threads": torch.get_num_threads()}
    if device == "cuda" and not merge_only:
        if worker is None and not prepare_only and workers > torch.cuda.device_count():
            raise ValueError("Expose one GPU per worker via CUDA_VISIBLE_DEVICES")
        hardware["gpu"] = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
    if (directory / "run.json").exists():
        previous = load_run(directory, inputs)
        state, history = previous["state"], previous["history"]
        if merge_only:
            hardware = previous["hardware"]
        if partial and "calibration" not in state:
            raise ValueError("Finish preparation before scoring or merging workers")
    else:
        if partial:
            raise ValueError("Missing prepared run")
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("Expected an empty run directory or a matching run.json")
        state, history = {}, []
        save_run(directory, inputs, hardware=hardware, state=state, history=history)

    # Freeze the original waveforms and all sampling decisions before loading the model.
    manifest_path = directory / "manifest.json"
    if "manifest" not in state:
        mapping = audioset.load_domains()
        rows = audioset.stream_rows(seed, event_pilot)
        with closing(rows):
            manifest = audioset.sample_clips(rows, mapping, quota, directory / "audio")
        manifest["domains_v1"] = mapping
        state["manifest"] = _save_json(manifest_path, manifest)
        state["sampling_seconds"] = perf_counter() - start
        save_run(directory, inputs, hardware=hardware, state=state, history=history)
    else:
        manifest = _read_json(manifest_path, state["manifest"])
    clips = manifest["clips"]
    groups = partition(clips, workers)

    # Cache continuous controls and scales separately so scoring resumes offline.
    codec = None
    calibration_path = directory / "calibration.json"
    if "calibration" not in state:
        codec = load_codec(device=device)
        before = perf_counter()
        calibration = prepare_calibration(
            directory,
            codec,
            clips,
            quantizer.scales,
            probe,
            seed,
            draws,
            inputs.cache_key,
        )
        state["calibration"] = _save_json(calibration_path, calibration)
        state["preparation_seconds"] = perf_counter() - before
        save_run(directory, inputs, hardware=hardware, state=state, history=history)
    else:
        calibration = _read_json(calibration_path, state["calibration"])

    # The primary key in scores is the durable progress cursor, even after a hard stop.
    key = fingerprint([inputs.cache_key, state["manifest"], state["calibration"]])
    if prepare_only:
        return {"key": key, "samples_per_worker": [sum(c["samples"] for c in group) for group in groups]}
    if worker is not None:
        return _worker(directory, worker, groups[worker], key, calibration, config)
    if workers > 1:
        del codec
        if device == "cuda" and not merge_only:
            torch.cuda.empty_cache()
        metrics = _parallel(directory, groups, key, calibration, config, merge_only)
    else:
        if codec is None:
            codec = load_codec(device=device)
        with closing(sqlite3.connect(directory / "scores.sqlite")) as db:
            initialize(db, key, calibration)
            metrics = _score(directory, db, codec, clips, calibration, config)
    with closing(sqlite3.connect(directory / "scores.sqlite")) as db:
        report(directory, db)
    metrics["elapsed_seconds"] = perf_counter() - start
    metrics["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if device == "cuda" and not merge_only:
        metrics["peak_cuda_mib"] = torch.cuda.max_memory_allocated() / 2**20
    metrics["bytes"] = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
    history.append(metrics)
    state["complete"] = True
    save_run(directory, inputs, hardware=hardware, state=state, history=history)
    return metrics


def main() -> None:
    """Require an explicit destination and duration, defaulting to the full sweep."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seconds", type=float, required=True, help="Decoded seconds per domain")
    parser.add_argument("--calibration-dir", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--levels", type=int, nargs="+", default=list(range(3, 65)))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draws", type=int, default=2, help="Stochastic encoder samples per recording and pink probe")
    parser.add_argument("--batch-size", type=int, default=12, help="Reconstructions of one clip per decoder call")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=1, help="Scoring processes, one per GPU with CUDA")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--prepare-only", action="store_true", help="Freeze inputs and caches, then stop")
    phase.add_argument("--worker", type=int, help="Score only this zero-based worker of a prepared run")
    phase.add_argument("--merge-only", action="store_true", help="Validate, merge and report existing worker scores")
    parser.add_argument(
        "--event-pilot", action="store_true", help="Small metadata-first sample with isolated percussion"
    )
    args = parser.parse_args()
    metrics = run_sweep(**vars(args))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
