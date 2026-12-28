"""Create or reuse the single FP32 VibeVoice calibration for M1 and the reconstruction sweep."""

import argparse
import hashlib
import platform
from pathlib import Path

import torch

from scripts.codec import CHANNELS, HOP, SAMPLE_RATE, load_codec
from scripts.records import RunInputs, fingerprint, load_run, save_run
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
            "num_channels": quantizer.num_channels,
            "num_levels": quantizer.num_levels,
            "alpha": quantizer.alpha,
        },
        seeds={"probe": seed},
        data={},
        models={"codec": CODEC},
        precision="float32",
        software=software,
    )


def load_calibration(output_dir: Path, *, seed: int = 0) -> ZeroFSQ:
    """Restore the FP32 grid without loading the codec or regenerating the probe."""
    quantizer = ZeroFSQ(num_channels=CHANNELS)
    inputs = _inputs(quantizer, seed)
    record = load_run(output_dir, inputs)
    state = record["state"]
    if not isinstance(state, dict) or not {"fingerprint", "probe_sha256", "scales"} <= state.keys():
        raise ValueError("Incomplete calibration state")
    if state["fingerprint"] != fingerprint([inputs.cache_key, state["probe_sha256"], state["scales"]]):
        raise ValueError("Damaged calibration fingerprint")
    scales = torch.tensor(state["scales"], dtype=torch.float32)
    if scales.shape != (CHANNELS,) or not torch.isfinite(scales).all() or (scales < 1e-5).any():
        raise ValueError("Invalid calibration scales")
    quantizer.scales.copy_(scales)
    return quantizer


def calibrate(output_dir: Path, *, seed: int = 0, local_files_only: bool = False) -> ZeroFSQ:
    """Run the frozen encoder once on CPU, or verify and reuse an existing calibration."""
    if (output_dir / "run.json").exists():
        return load_calibration(output_dir, seed=seed)

    # Keep one canonical realization, including the bytes sent to the encoder.
    quantizer = ZeroFSQ(num_channels=CHANNELS)
    inputs = _inputs(quantizer, seed)
    config = inputs.config
    model = load_codec(local_files_only=local_files_only)
    probe = quantizer.calibrate_from_pink_noise(
        model,
        sr=SAMPLE_RATE,
        duration_sec=config["samples"] / SAMPLE_RATE,
        percentile=config["percentile"],
        target_rms=config["std"],
        seed=seed,
    )
    probe_sha256 = hashlib.sha256(probe.numpy()).hexdigest()
    scales = quantizer.scales.tolist()
    state = {
        "probe_sha256": probe_sha256,
        "scales": scales,
        "fingerprint": fingerprint([inputs.cache_key, probe_sha256, scales]),
    }
    hardware = {"device": "cpu", "architecture": platform.machine(), "threads": torch.get_num_threads()}

    # JSON preserves every FP32 value exactly. Check the saved representation before use.
    save_run(output_dir, inputs, hardware=hardware, state=state, history=[])
    restored = load_calibration(output_dir, seed=seed)
    torch.testing.assert_close(restored.scales, quantizer.scales, atol=0, rtol=0)
    return restored


def main() -> None:
    """Write the reusable calibration record under runs/."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--offline", action="store_true", help="Require the pinned codec in the Hub cache")
    args = parser.parse_args()
    calibrate(args.output_dir, seed=args.seed, local_files_only=args.offline)
    print(args.output_dir / "run.json")


if __name__ == "__main__":
    main()
