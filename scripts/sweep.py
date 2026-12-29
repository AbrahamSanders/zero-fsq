"""Sample AudioSet and run or resume the S03 reconstruction sweep in one runs/ directory."""

import argparse
import json
import resource
import sqlite3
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
    for draw, level, grid in tasks:
        z = item["latents"][draw]
        scale = scales[grid.source]
        indices, values = quantize(z, scale, grid, level)
        frames.append(values)
        diagnostics = (None, None, None)
        if draw or (level == 25 and grid == POINT):
            # Compare each draw with the deterministic encoding on this same grid.
            baseline, _ = quantize(mean, scale, grid, level)
            displacement = (indices - baseline).abs()
            outside = (z.abs() > 3 * scale).float().mean().item()
            diagnostics = (outside, displacement.float().mean().item(), (displacement > 0).float().mean().item())
        details.append(diagnostics)

    latents = torch.stack(frames)
    scores = decode_scores(codec, latents, reference)
    rows = []
    for (draw, level, grid), score, extra in zip(tasks, scores, details, strict=True):
        control = item["continuous_db"][draw]
        domain = clip["domain"]
        rows.append(
            (
                clip["clip_id"],
                draw,
                level,
                grid.name,
                domain,
                grid.overlaps(domain),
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
def run_sweep(
    output_dir: Path,
    *,
    seconds: float,
    calibration_dir: Path = RUNS_DIR / "s02/review",
    levels: tuple[int, ...] = tuple(range(3, 65)),
    seed: int = 0,
    draws: int = 2,
    batch_size: int = 12,
    device: str = "cpu",
    event_pilot: bool = False,
) -> dict:
    """Run both families and paired L=25 checks. Seconds are per domain, draws exclude the encoder mean."""
    start = perf_counter()
    quota = round(seconds * SAMPLE_RATE)
    if quota < 2 or seed < 0 or batch_size < 1 or draws < 1:
        raise ValueError("Expected positive quota, batch size and draws, and a nonnegative seed")
    if 25 not in levels or len(set(levels)) != len(levels) or not set(levels).issubset(range(3, 65)):
        raise ValueError("Use unique levels in 3..64 including 25")
    quantizer, probe, probe_seed, s02 = load_calibration(calibration_dir)
    software = experiment_versions(sweep=True)
    software.pop("pytest", None)
    software.update(numpy=version("numpy"), pyarrow=version("pyarrow"))
    config = {
        "protocol": 1,
        "sample_rate": SAMPLE_RATE,
        "hop": HOP,
        "quota_samples": quota,
        "levels": sorted(levels),
        "draws": draws,
        "batch_size": batch_size,
        "device": device,
        "threads": torch.get_num_threads(),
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
    if device == "cuda":
        hardware["gpu"] = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
    if (directory / "run.json").exists():
        previous = load_run(directory, inputs)
        state, history = previous["state"], previous["history"]
    else:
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

    # Cache continuous controls and scales separately so scoring resumes offline.
    codec = load_codec(device=device)
    calibration_path = directory / "calibration.json"
    if "calibration" not in state:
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
    with closing(sqlite3.connect(directory / "scores.sqlite")) as db:
        initialize(db, key, calibration)
        metrics = _score(directory, db, codec, clips, calibration, config)
        report(directory, db)
    metrics["elapsed_seconds"] = perf_counter() - start
    metrics["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if device == "cuda":
        metrics["peak_cuda_mib"] = torch.cuda.max_memory_allocated() / 2**20
    metrics["bytes"] = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
    history.append(metrics)
    state["complete"] = True
    save_run(directory, inputs, hardware=hardware, state=state, history=history)
    return metrics


def main() -> None:
    """Require an explicit destination and duration, defaulting to the full level grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seconds", type=float, required=True, help="Decoded seconds per domain")
    parser.add_argument("--calibration-dir", type=Path, default=RUNS_DIR / "s02/review")
    parser.add_argument("--levels", type=int, nargs="+", default=list(range(3, 65)))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--event-pilot", action="store_true", help="Small metadata-first sample with isolated percussion"
    )
    args = parser.parse_args()
    metrics = run_sweep(**vars(args))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
