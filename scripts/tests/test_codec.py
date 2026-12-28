"""CPU fixtures for VibeVoice shapes, final padding and recording boundaries."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from scripts.calibrate import calibrate, load_calibration
from scripts.codec import CHANNELS, FRAME_RATE, HOP, SAMPLE_RATE, CodecStream, VibeVoice
from scripts.stack import CODEC


@pytest.fixture
def codec() -> VibeVoice:
    """Stand in for the pinned codec without requiring Transformers or its weights."""
    model = Mock(device=torch.device("cpu"), dtype=torch.float32)
    return VibeVoice(model)


def test_square_layout(codec: VibeVoice) -> None:
    """A square time/channel slice must keep every value at its native coordinate."""
    assert (SAMPLE_RATE, HOP, FRAME_RATE, CHANNELS) == (24_000, 3_200, 7.5, 64)
    audio = torch.zeros(2, 1, 64 * HOP)
    latents = torch.arange(2 * 64 * 64, dtype=torch.float32).reshape(2, 64, 64)
    codec.model.encode.return_value = SimpleNamespace(latents=latents)
    codec.model.decode.return_value = SimpleNamespace(audio=audio)
    encoded = codec.encode(audio)
    codec.model.encode.assert_called_once_with(audio, sample=False, use_cache=False, padding_cache=None)
    assert torch.equal(encoded.latents, latents)
    assert encoded.valid_samples == audio.shape[-1]
    decoded = codec.decode(encoded.latents)
    codec.model.decode.assert_called_once_with(latents, use_cache=False, padding_cache=None)
    assert decoded.shape == audio.shape


def test_stream_boundaries(codec: VibeVoice) -> None:
    """Interleave independent caches, then finish with a partial hop and start fresh."""
    audio = torch.ones(1, 1, HOP)
    frame = torch.ones(1, 1, CHANNELS)
    encoder_cache, decoder_cache = object(), object()
    codec.model.encode.return_value = SimpleNamespace(latents=frame, padding_cache=encoder_cache)
    codec.model.decode.return_value = SimpleNamespace(audio=audio, padding_cache=decoder_cache)
    stream = CodecStream("one")
    with pytest.raises(ValueError, match="whole hops"):
        codec.encode(audio[..., :-1], stream=stream)
    codec.model.encode.assert_not_called()

    codec.encode(audio, stream=stream)
    codec.decode(frame, stream=stream)
    last = codec.encode(audio[..., :1], stream=stream, final=True)
    assert last.valid_samples == 1
    assert codec.model.encode.call_args.kwargs == {"sample": False, "use_cache": True, "padding_cache": encoder_cache}
    padded = codec.model.encode.call_args.args[0]
    assert padded.shape == audio.shape
    assert padded[0, 0, 0] == 1 and not padded[..., 1:].any()
    decoded = codec.decode(last.latents, stream=stream)
    codec.model.decode.assert_called_with(frame, use_cache=True, padding_cache=decoder_cache)
    assert decoded.shape[-1] == HOP
    with pytest.raises(ValueError, match="new stream"):
        codec.encode(audio, stream=stream)

    fresh = CodecStream("two")
    codec.encode(audio, stream=fresh)
    codec.decode(frame, stream=fresh)
    codec.model.encode.assert_called_with(audio, sample=False, use_cache=True, padding_cache=None)
    codec.model.decode.assert_called_with(frame, use_cache=True, padding_cache=None)


def test_invalid_inputs_and_codec_drift(codec: VibeVoice) -> None:
    """Reject malformed audio, transposed frames and extra samples before concatenation."""
    audio = torch.zeros(1, 1, 2 * HOP)
    with pytest.raises(ValueError, match="sample=False"):
        codec.encode(audio, sample=True)
    with pytest.raises(ValueError, match="24 kHz"):
        codec.encode(audio, sample_rate=16_000)
    with pytest.raises(ValueError, match="mono"):
        codec.encode(audio.expand(-1, 2, -1))
    with pytest.raises(ValueError, match="nonempty"):
        codec.encode(audio[..., :0])
    transposed = torch.zeros(1, CHANNELS, 2)
    codec.model.encode.return_value = SimpleNamespace(latents=transposed)
    with pytest.raises(ValueError, match="latent shape"):
        codec.encode(audio)
    with pytest.raises(ValueError, match="latents"):
        codec.decode(transposed)
    codec.model.decode.return_value = SimpleNamespace(audio=audio[..., :-1])
    with pytest.raises(ValueError, match="waveform shape"):
        codec.decode(transposed.transpose(1, 2))


@pytest.mark.integration
def test_calibration_record(codec: VibeVoice, run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Check probe provenance, single-pass reuse, stale settings and damaged scales."""
    latents = torch.linspace(-2, 3, 225 * CHANNELS).reshape(1, 225, CHANNELS)
    codec.model.encode.return_value = SimpleNamespace(latents=latents)
    loader = Mock(return_value=codec)
    monkeypatch.setattr("scripts.calibrate.load_codec", loader)
    quantizer = calibrate(run_dir, seed=17)
    repeated = calibrate(run_dir, seed=17)
    loader.assert_called_once()
    codec.model.encode.assert_called_once()
    assert torch.equal(quantizer.scales, repeated.scales)
    probe = codec.model.encode.call_args.args[0]
    assert probe.shape == (1, 1, 720_000)
    path = run_dir / "run.json"
    record = json.loads(path.read_text())
    inputs = record["inputs"]
    assert inputs["models"]["codec"]["revision"] == CODEC.revision
    assert inputs["precision"] == "float32"
    assert inputs["seeds"]["probe"] == 17
    assert inputs["config"]["num_levels"] == 25 and inputs["config"]["alpha"] == 0.75
    assert record["state"]["probe_sha256"] == hashlib.sha256(probe.numpy()).hexdigest()

    with pytest.raises(ValueError, match="Stale"):
        calibrate(run_dir, seed=18)
    record["state"]["scales"][0] *= 2
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="fingerprint"):
        load_calibration(run_dir, seed=17)
