"""Opt-in S02 checks against the cached public tokenizer on CPU."""

from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from scripts.calibrate import calibrate
from scripts.codec import CHANNELS, HOP, SAMPLE_RATE, CodecStream, VibeVoice, load_codec
from scripts.records import recording_id
from zero_fsq import ZeroFSQ

pytestmark = pytest.mark.integration


def _check_frames(label: str, actual: torch.Tensor, reference: torch.Tensor, *, atol: float = 1e-5) -> None:
    """Compare all [B, T, D] values, logging both boundary frames and the worst error."""
    assert actual.shape == reference.shape
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
    errors = (actual - reference).abs()
    print(
        f"{label} shape={tuple(actual.shape)} max_abs={errors.max().item():.8g} "
        f"first={errors[:, 0].max().item():.8g} last={errors[:, -1].max().item():.8g}"
    )
    torch.testing.assert_close(actual, reference, atol=atol, rtol=1e-5)


def _check_playback(codec: VibeVoice, stream: CodecStream, frames: torch.Tensor, label: str) -> torch.Tensor:
    """Check the full padded waveform, including every sample on both sides of each join."""
    reference = codec.decode(frames)
    blocks = [codec.decode(frame, stream=stream) for frame in frames.split(1, dim=1)]
    playback = torch.cat(blocks, dim=-1)
    assert playback.shape == reference.shape == (1, 1, 64 * HOP)
    actual_hops = playback.view(1, 64, HOP)
    reference_hops = reference.view(1, 64, HOP)
    # FP32 convolution roundoff on this fixture is documented in the S02 stage record.
    _check_frames(label, actual_hops, reference_hops, atol=2e-5)
    relative_rms = torch.linalg.vector_norm(playback - reference) / torch.linalg.vector_norm(reference)
    print(f"{label} relative_rms={relative_rms.item():.8g}")
    assert relative_rms < 1e-5
    return blocks[0]


def _check_projection(quantizer: ZeroFSQ, indices: torch.Tensor) -> None:
    """Measure the error budget for a sum of 64 contributions against one unfused affine map."""
    generator = torch.Generator().manual_seed(5)
    weight = torch.randn(128, CHANNELS, generator=generator) / CHANNELS**0.5
    bias = torch.randn(128, generator=generator) / CHANNELS**0.5
    frames = quantizer.decode(indices)
    contributions = frames.unsqueeze(-1) * weight.T + bias / CHANNELS
    direct = F.linear(frames, weight, bias)
    summed = contributions.sum(dim=-2)
    _check_frames("FP32 projection", summed, direct)

    # Cast each stored contribution once. Compare to a direct BF16 linear layer.
    direct = F.linear(frames.bfloat16(), weight.bfloat16(), bias.bfloat16()).float()
    summed = contributions.bfloat16().sum(dim=-2).float()
    errors = (summed - direct).abs()
    relative_rms = torch.linalg.vector_norm(errors) / torch.linalg.vector_norm(direct)
    print(f"BF16 projection max_abs={errors.max().item():.8g} relative_rms={relative_rms.item():.8g}")
    assert relative_rms < 0.01


def test_complete_recordings() -> None:
    """Match ordinary batched encoding to the pinned extractor and raw model."""
    codec = load_codec(local_files_only=True)
    audio = torch.randn(2, 1, 5000, generator=torch.Generator().manual_seed(21))
    audio[0] *= 0.02
    audio[1] *= 0.2
    encoded = codec.encode(audio)
    assert encoded.valid_samples == 5000
    examples = [item[0].numpy() for item in audio]
    inputs = codec.feature_extractor(examples, sampling_rate=SAMPLE_RATE)
    assert inputs.input_values.shape == (2, 1, 2 * HOP)
    assert not inputs.input_values[..., 5000:].any()
    rms = inputs.input_values[..., :5000].square().mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.full_like(rms, 10 ** (-25 / 20)), atol=1e-5, rtol=1e-5)
    reference = codec.model.encode(inputs.input_values, sample=False).latents
    _check_frames("whole recordings", encoded.latents, reference)


def test_vibevoice_streaming(run_dir: Path) -> None:
    """Compare live encoding with a matched uncached pass and check single-frame playback."""
    quantizer = calibrate(run_dir)
    reloaded = ZeroFSQ.from_pretrained(run_dir)
    torch.testing.assert_close(reloaded.scales, quantizer.scales, atol=0, rtol=0)
    codec = load_codec(local_files_only=True)
    assert not codec.model.training and not any(p.requires_grad for p in codec.parameters())

    # Simulate a change in microphone level at each boundary and leave a partial final hop.
    generator = torch.Generator().manual_seed(42)
    audio = torch.randn(1, 1, 64 * HOP - 123, generator=generator)
    slices = audio.split([19 * HOP, 44 * HOP, HOP - 123], dim=-1)
    chunks = [chunk * gain for chunk, gain in zip(slices, [0.02, 0.20, 0.06], strict=True)]
    stream = CodecStream(recording_id("fixture", "mix"))
    parts = [codec.encode(chunk, stream=stream, final=i == 2) for i, chunk in enumerate(chunks)]
    assert sum(part.valid_samples for part in parts) == audio.shape[-1]
    streamed = torch.cat([part.latents for part in parts], dim=1)

    # Isolate the cache by giving the uncached encoder identical per-chunk gains and padding.
    # Calling codec.encode on the concatenation would normalize the waveform a second time.
    normalized = []
    for chunk in chunks:
        inputs = codec.feature_extractor(chunk[0, 0].numpy(), sampling_rate=SAMPLE_RATE)
        normalized.append(inputs.input_values)
    joined = torch.cat(normalized, dim=-1)
    assert joined.shape == (1, 1, 64 * HOP)
    reference = codec.model.encode(joined, sample=False, use_cache=False).latents
    assert reference.shape == (1, 64, CHANNELS)
    _check_frames("encoder", streamed, reference)

    # Use separate recordings for the continuous and quantized reconstructions.
    continuous = CodecStream(recording_id("fixture", "continuous"))
    _check_playback(codec, continuous, reference, "continuous decoder")
    codes = quantizer.encode(reference)
    streamed_codes = reloaded.encode(streamed)
    assert torch.equal(streamed_codes, codes)
    frames = quantizer.decode(codes)
    streamed_frames = reloaded.decode(streamed_codes)
    assert torch.equal(streamed_frames, frames)
    first_block = _check_playback(codec, stream, frames, "M1 decoder")
    assert stream.encoder_cache is not stream.decoder_cache

    # The next recording must reproduce the same start without any prior context.
    fresh = CodecStream(recording_id("fixture", "enrollment"))
    first = codec.encode(chunks[0], stream=fresh)
    start = codec.decode(frames[:, :1], stream=fresh)
    _check_frames("encoder reset", first.latents, parts[0].latents)
    _check_frames("decoder reset", start, first_block)
    _check_projection(reloaded, codes)
