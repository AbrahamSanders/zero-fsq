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
from zero_fsq import ZeroFSQ


@pytest.fixture
def codec() -> VibeVoice:
    """Stand in for the pinned codec without requiring Transformers or its weights."""
    model = Mock(device=torch.device("cpu"), dtype=torch.float32)
    extractor = Mock(pad_to_multiple_of=HOP)
    return VibeVoice(model, extractor)


def test_extractor_padding_mismatch() -> None:
    """Warn at construction and leave the extractor's padding configuration intact."""
    extractor = Mock(pad_to_multiple_of=1600)
    with pytest.warns(UserWarning, match="pad_to_multiple_of=1600.*3200"):
        VibeVoice(Mock(), extractor)
    assert extractor.pad_to_multiple_of == 1600


def test_missing_final_frame(codec: VibeVoice) -> None:
    """A partial hop still requires a frame even if the extractor omits padding."""
    audio = torch.zeros(1, 1, HOP + 1)
    codec.feature_extractor.return_value = SimpleNamespace(input_values=audio)
    latents = torch.zeros(1, 1, CHANNELS)
    codec.model.encode.return_value = SimpleNamespace(latents=latents)
    with pytest.raises(ValueError, match=r"Expected latent shape \(1, 2, 64\)"):
        codec.encode(audio)


def test_square_layout(codec: VibeVoice) -> None:
    """A square time/channel slice must keep every value at its native coordinate."""
    assert (SAMPLE_RATE, HOP, FRAME_RATE, CHANNELS) == (24_000, 3_200, 7.5, 64)
    audio = torch.zeros(2, 1, 64 * HOP)
    prepared = torch.ones_like(audio)
    codec.feature_extractor.return_value = SimpleNamespace(input_values=prepared)
    latents = torch.arange(2 * 64 * 64, dtype=torch.float32).reshape(2, 64, 64)
    codec.model.encode.return_value = SimpleNamespace(latents=latents)
    codec.model.decode.return_value = SimpleNamespace(audio=audio)
    encoded = codec.encode(audio)
    examples = codec.feature_extractor.call_args.args[0]
    assert len(examples) == 2 and all(example.shape == (64 * HOP,) for example in examples)
    codec.model.encode.assert_called_once_with(prepared, sample=False, use_cache=False, padding_cache=None)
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
    padded = torch.zeros_like(audio)
    padded[..., 0] = 0.05
    codec.feature_extractor.side_effect = [
        SimpleNamespace(input_values=audio),
        SimpleNamespace(input_values=padded),
        SimpleNamespace(input_values=audio),
    ]
    codec.model.encode.return_value = SimpleNamespace(latents=frame, padding_cache=encoder_cache)
    codec.model.decode.return_value = SimpleNamespace(audio=audio, padding_cache=decoder_cache)
    stream = CodecStream("one")
    with pytest.raises(ValueError, match="whole hops"):
        codec.encode(audio[..., :-1], stream=stream)
    codec.feature_extractor.assert_not_called()
    codec.model.encode.assert_not_called()

    codec.encode(audio, stream=stream)
    codec.decode(frame, stream=stream)
    last = codec.encode(audio[..., :1], stream=stream, final=True)
    assert last.valid_samples == 1
    assert codec.model.encode.call_args.kwargs == {"sample": False, "use_cache": True, "padding_cache": encoder_cache}
    assert codec.feature_extractor.call_args.args[0][0].shape == (1,)
    assert codec.feature_extractor.call_args.kwargs == {"sampling_rate": SAMPLE_RATE}
    assert torch.equal(codec.model.encode.call_args.args[0], padded)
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
    codec.feature_extractor.return_value = SimpleNamespace(input_values=audio)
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
    """Calibrate the raw encoder once, then load just the quantizer independently."""
    latents = torch.linspace(-2, 3, 225 * CHANNELS).reshape(1, 225, CHANNELS)
    codec.model.encode.return_value = SimpleNamespace(latents=latents)
    loader = Mock(return_value=codec)
    monkeypatch.setattr("scripts.calibrate.load_codec", loader)
    quantizer = calibrate(run_dir, seed=17)
    repeated = ZeroFSQ.from_pretrained(run_dir)
    loader.assert_called_once()
    codec.model.encode.assert_called_once()
    codec.feature_extractor.assert_not_called()
    assert codec.model.encode.call_args.kwargs == {"sample": False}
    assert torch.equal(quantizer.scales, repeated.scales)
    probe = codec.model.encode.call_args.args[0]
    assert probe.shape == (1, 1, 720_000)
    assert probe.std().item() == pytest.approx(0.08, abs=1e-6)
    path = run_dir / "run.json"
    record = json.loads(path.read_text())
    inputs = record["inputs"]
    assert inputs["models"]["codec"]["revision"] == CODEC.revision
    assert inputs["precision"] == "float32"
    assert inputs["seeds"]["probe"] == 17
    assert inputs["config"]["num_levels"] == 25 and inputs["config"]["alpha"] == 0.75
    assert record["state"]["probe_sha256"] == hashlib.sha256(probe.numpy()).hexdigest()
    assert "scales" not in record["state"]
    artifacts = record["state"]["artifacts"]
    assert set(artifacts) == {"quantizer_config.json", "quantizer.pt", "pink_probe.pt"}
    for name, checksum in artifacts.items():
        assert hashlib.sha256((run_dir / name).read_bytes()).hexdigest() == checksum
    with monkeypatch.context() as patch:
        patch.setattr(torch, "set_num_threads", Mock(side_effect=AssertionError("changed thread count")))
        restored, original, seed, key = load_calibration(run_dir)
    assert torch.equal(restored.scales, repeated.scales) and torch.equal(original, probe)
    assert seed == 17 and key == record["state"]["fingerprint"]
    (run_dir / "pink_probe.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="fingerprint"):
        load_calibration(run_dir)
    assert torch.equal(ZeroFSQ.from_pretrained(run_dir).scales, quantizer.scales)

    # Re-running calibration is a fresh pass. A different run cannot overwrite these files.
    calibrate(run_dir, seed=17)
    assert codec.model.encode.call_count == 2
    with pytest.raises(ValueError, match="Stale"):
        calibrate(run_dir, seed=18)
    assert codec.model.encode.call_count == 2
