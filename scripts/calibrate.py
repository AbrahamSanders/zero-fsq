"""Calibrate ZeroFSQ once on the pinned VibeVoice encoder and save a portable quantizer."""

import argparse
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from scripts.codec import CHANNELS, HOP, SAMPLE_RATE, load_codec
from scripts.records import RunInputs, check_run_directory, fingerprint, load_run, save_run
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


def load_calibration(directory: Path) -> tuple[ZeroFSQ, torch.Tensor, int, str]:
    """Verify a shared S02 run and return the quantizer, original waveform, seed and fingerprint."""
    record = json.loads((directory / "run.json").read_text())
    seed = record["inputs"]["seeds"]["probe"]
    inputs = _inputs(ZeroFSQ(), seed)
    record = load_run(directory, inputs)
    state = record["state"]
    artifacts = {}
    for name in ("quantizer_config.json", "quantizer.pt", "pink_probe.pt"):
        artifacts[name] = hashlib.sha256((directory / name).read_bytes()).hexdigest()
    identity = fingerprint([inputs.cache_key, state["probe_sha256"], artifacts])
    if artifacts != state["artifacts"] or identity != state["fingerprint"]:
        raise ValueError("S02 calibration fingerprint mismatch")
    quantizer = ZeroFSQ.from_pretrained(directory)
    if quantizer.config != ZeroFSQ().config:
        raise ValueError("Expected the S02 operating point")
    probe = torch.load(directory / "pink_probe.pt", map_location="cpu", weights_only=True)
    if probe.shape != (1, 1, inputs.config["samples"]) or probe.dtype != torch.float32:
        raise ValueError("Invalid S02 probe format")
    if hashlib.sha256(probe.numpy()).hexdigest() != state["probe_sha256"]:
        raise ValueError("S02 probe fingerprint mismatch")
    return quantizer, probe, seed, identity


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

    # Keep the original waveform for diagnostics, separate from the portable quantizer.
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as staging:
        probe_path = Path(staging) / "pink_probe.pt"
        torch.save(probe, probe_path)
        paths = (*quantizer.save_pretrained(staging), probe_path)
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
