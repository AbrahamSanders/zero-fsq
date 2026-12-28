"""Portable quantizer checkpoints, independent of any experiment or codec."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from zero_fsq import ZeroFSQ, ZeroFSQConfig


def test_pretrained_round_trip(tmp_path: Path) -> None:
    """A nondefault grid and scales can share a directory with another model."""
    directory = tmp_path / "checkpoint"
    directory.mkdir()
    other_config = directory / "config.json"
    other_config.write_text('{"model_type": "qwen3"}')
    quantizer = ZeroFSQ(num_channels=3, num_levels=16, alpha=0.625)
    quantizer.scales.copy_(torch.tensor([1e-5, 2.75, 13.25]))
    config_path, weights_path = quantizer.save_pretrained(directory)
    assert config_path == directory / "quantizer_config.json"
    assert weights_path == directory / "quantizer.pt"
    assert other_config.read_text() == '{"model_type": "qwen3"}'
    assert quantizer.config == ZeroFSQConfig(3, 16, 0.625)
    assert json.loads(config_path.read_text()) == asdict(quantizer.config)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    assert set(state) == {"scales"}
    torch.testing.assert_close(state["scales"], quantizer.scales, atol=0, rtol=0)

    restored = ZeroFSQ.from_pretrained(str(directory))
    assert restored.config == quantizer.config
    torch.testing.assert_close(restored.scales, quantizer.scales, atol=0, rtol=0)
    indices = torch.arange(16)[:, None].expand(-1, 3)
    expected = quantizer.decode(indices)
    actual = restored.decode(indices)
    assert torch.equal(actual, expected)
    recovered = restored.encode(expected)
    assert torch.equal(recovered, indices)


def test_missing_settings(tmp_path: Path) -> None:
    """Reject partial configuration even if a constructor default would work."""
    config_path, _ = ZeroFSQ().save_pretrained(tmp_path)
    config_path.write_text('{"num_channels": 64, "num_levels": 25}')
    with pytest.raises(ValueError, match="configuration"):
        ZeroFSQ.from_pretrained(tmp_path)


@pytest.mark.parametrize("invalid", [0.0, -1.0, torch.nan, torch.inf])
def test_invalid_scales(tmp_path: Path, invalid: float) -> None:
    """Prevent invalid scale buffers from entering a loaded grid."""
    _, weights_path = ZeroFSQ(num_channels=2).save_pretrained(tmp_path)
    torch.save({"scales": torch.tensor([1.0, invalid])}, weights_path)
    with pytest.raises(ValueError, match="scales"):
        ZeroFSQ.from_pretrained(tmp_path)


def test_incompatible_state(tmp_path: Path) -> None:
    """Require the state dict to agree with the declared channel count."""
    _, weights_path = ZeroFSQ(num_channels=2).save_pretrained(tmp_path)
    torch.save({"scales": torch.ones(3)}, weights_path)
    with pytest.raises(RuntimeError, match="size mismatch"):
        ZeroFSQ.from_pretrained(tmp_path)
