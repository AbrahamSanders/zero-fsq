"""Prepare paired continuous controls and calibration sets once for the reconstruction sweep."""

import hashlib
from pathlib import Path

import torch

from scripts.audioset import DOMAINS, read_audio
from scripts.codec import SAMPLE_RATE, VibeVoice
from scripts.reconstruction import CONSTANTS, real_scales, si_sdr
from scripts.records import fingerprint


def file_hash(path: Path) -> str:
    """Checksum a cached tensor file before reusing its contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_seeds(seed: int, clip_id: str, draws: int) -> list[int]:
    """Make each native encoder draw independent of processing and restart order."""
    return [int(fingerprint([seed, clip_id, i])[:15], 16) for i in range(1, draws + 1)]


def _sample(codec: VibeVoice, waveform: torch.Tensor, seed: int, *, raw: bool) -> torch.Tensor:
    """Run the pinned sigma-VAE sampler in an isolated RNG context."""
    device = codec.model.device
    cuda = device.type == "cuda"
    with torch.random.fork_rng(devices=[device] if cuda else []):
        if cuda:
            torch.cuda.manual_seed(seed)
        else:
            torch.random.default_generator.manual_seed(seed)
        if raw:
            output = codec.model.encode(waveform, sample=True)
        else:
            output = codec.encode(waveform, sample=True)
        return output.latents.cpu()


def decode_scores(codec: VibeVoice, frames: torch.Tensor, reference: torch.Tensor) -> list[float]:
    """Score [batch, time, 64] against one unpadded original, dropping only final codec padding."""
    decoded = codec.decode(frames)
    aligned = decoded[:, 0, : reference.numel()]
    scores = si_sdr(aligned, reference)
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite reconstruction score")
    return scores.tolist()


def _encode_clip(codec: VibeVoice, audio: torch.Tensor, seeds: list[int]) -> dict:
    """Cache a deterministic encoding at draw zero and a continuous control per draw."""
    waveform = audio[None, None, :]
    encoded = codec.encode(waveform)
    frames = [encoded.latents.cpu()]
    for seed in seeds:
        draw = _sample(codec, waveform, seed, raw=False)
        frames.append(draw)
    latents = torch.cat(frames)
    reference = audio.to(codec.model.device)
    scores = decode_scores(codec, latents, reference)
    return {"latents": latents, "continuous_db": scores, "seeds": seeds}


def _probe_checks(
    codec: VibeVoice, probe: torch.Tensor, pink: torch.Tensor, seeds: list[int]
) -> tuple[dict, torch.Tensor]:
    """Hold the waveform fixed across amplitude checks and the pooled pink VAE draws."""
    processed = codec.feature_extractor([probe[0, 0].numpy()], sampling_rate=SAMPLE_RATE)
    variants = {
        "sd_0.08": probe,
        "normalized": processed.input_values,
        "sd_0.02": probe / 4,
        "sd_0.04": probe / 2,
        "sd_0.16": probe * 2,
    }
    measurements = {}
    for name, waveform in variants.items():
        raw = waveform.to(codec.model.device)
        output = codec.model.encode(raw, sample=False)
        scales = real_scales(output.latents.cpu())
        rms = waveform.square().mean().sqrt().item()
        measurements[name] = {"rms": rms, "scales": scales.tolist(), "delta_from_s02": (scales - pink).tolist()}

    # Native sampling sees the S02 amplitude, with no additional normalization.
    raw = probe.to(codec.model.device)
    draws = [_sample(codec, raw, seed, raw=True) for seed in seeds]
    frames = torch.cat(draws)
    return measurements, real_scales(frames)


def prepare_calibration(
    directory: Path,
    codec: VibeVoice,
    clips: list[dict],
    pink: torch.Tensor,
    probe: torch.Tensor,
    seed: int,
    draws: int,
    key: str,
) -> dict:
    """Persist per-clip draws on CPU, then pool all frames without weighting short clips equally."""
    cache = directory / "latents"
    cache.mkdir(exist_ok=True)
    hashes = {}
    means = {domain: [] for domain in DOMAINS}
    sampled = []
    for clip in clips:
        clip_id = clip["clip_id"]
        path = cache / f"{clip_id}.pt"
        if path.exists():
            item = torch.load(path, weights_only=True, map_location="cpu")
            if item["key"] != key or item["sha256"] != clip["sha256"]:
                raise ValueError("Stale latent cache")
        else:
            audio = read_audio(directory / "audio", clip)
            seeds = draw_seeds(seed, clip_id, draws)
            item = _encode_clip(codec, audio, seeds)
            item.update(key=key, sha256=clip["sha256"])
            temporary = path.with_suffix(".tmp")
            torch.save(item, temporary)
            temporary.replace(path)
        hashes[clip_id] = file_hash(path)
        means[clip["domain"]].append(item["latents"][0])
        sampled.append(item["latents"][1:].flatten(0, 1))

    # Freeze all scale vectors before evaluating any quantized reconstruction.
    scales = {"pink": pink}
    pooled = []
    for domain, parts in means.items():
        frames = torch.cat(parts)
        scales[domain] = real_scales(frames)
        pooled.append(frames)
    all_frames = torch.cat(pooled)
    scales["pooled"] = real_scales(all_frames)
    sampled_frames = torch.cat(sampled)
    scales["sampled-real"] = real_scales(sampled_frames)
    for c in CONSTANTS:
        scales[f"c={c}"] = torch.full_like(pink, c)
    seeds = draw_seeds(seed, "pink", draws)
    probes, scales["sampled-pink"] = _probe_checks(codec, probe, pink, seeds)
    return {
        "scales": {source: values.tolist() for source, values in scales.items()},
        "probe_checks": probes,
        "pink_draw_seeds": seeds,
        "latent_sha256": hashes,
    }
