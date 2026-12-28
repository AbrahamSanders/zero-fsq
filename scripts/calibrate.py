"""Calibrate ZeroFSQ once on the pinned VibeVoice encoder and save a portable quantizer."""

import argparse
import hashlib
import platform
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from scripts.codec import CHANNELS, HOP, SAMPLE_RATE, load_codec
from scripts.records import RunInputs, check_run_directory, fingerprint, save_run
from scripts.stack import CODEC, experiment_versions
from zero_fsq import ZeroFSQ


def _inputs(quantizer: ZeroFSQ, seed: int) -> RunInputs:
    """Identify the fixed §2 recipe independently of the directory or consumer."""
    software = experiment_versions()
    software.pop("pytest", None)  # Optional on training hosts.
    samples = SAMPLE_RATE * 30
    return RunInputs(
        config={
            "sample_rate": SAMPLE_RATE,
            "hop": HOP,
            "samples": samples,
            "frames": samples // HOP,
            "floor_hz": 80,
            "std": 0.08,
            "sample": False,
            "percentile": 0.999,
            "interpolation": "linear",
            "scale_floor": 1e-5,
            **asdict(quantizer.config),
        },
        seeds={"probe": seed},
        data={},
        models={"codec": CODEC},
        precision="float32",
        software=software,
    )


def calibrate(output_dir: Path, *, seed: int = 0) -> ZeroFSQ:
    """Fit the scales on CPU in a single pass and record provenance under runs/."""
    quantizer = ZeroFSQ(num_channels=CHANNELS)
    inputs = _inputs(quantizer, seed)
    output_dir = check_run_directory(output_dir, inputs)
    config = inputs.config
    # The probe already has the prescribed amplitude and an integral number of hops.
    codec = load_codec()
    probe = quantizer.calibrate_from_pink_noise(
        codec.model,
        sr=SAMPLE_RATE,
        duration_sec=config["samples"] / SAMPLE_RATE,
        percentile=config["percentile"],
        target_rms=config["std"],
        seed=seed,
    )
    probe_sha256 = hashlib.sha256(probe.numpy()).hexdigest()

    # Stage both files before replacing any previous artifacts for this run.
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging:
        paths = quantizer.save_pretrained(staging)
        artifacts = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        for path in paths:
            path.replace(output_dir / path.name)

    state = {
        "probe_sha256": probe_sha256,
        "artifacts": artifacts,
        "fingerprint": fingerprint([inputs.cache_key, probe_sha256, artifacts]),
    }
    hardware = {"device": "cpu", "architecture": platform.machine(), "threads": torch.get_num_threads()}

    save_run(output_dir, inputs, hardware=hardware, state=state, history=[])
    return quantizer


def main() -> None:
    """Write the reusable calibration record under runs/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    calibrate(args.output_dir, seed=args.seed)
    print(args.output_dir)


if __name__ == "__main__":
    main()
