"""Offline checks of §2's grid, precision and synthetic calibration."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from zero_fsq import ZeroFSQ


def test_reconstruction_grids() -> None:
    """All levels, including even grids in the sweep, survive a round trip."""
    scales = torch.tensor([1e-5, 0.25, 1.0, 7.625])
    for levels in range(3, 65):
        quantizer = ZeroFSQ(num_channels=4, num_levels=levels)
        quantizer.scales.copy_(scales)
        indices = torch.arange(levels)[:, None].expand(-1, 4)
        grid = quantizer.decode(indices)
        assert torch.isfinite(grid).all()
        assert (grid.diff(dim=0) > 0).all()
        assert torch.equal(grid, -grid.flip(0))
        torch.testing.assert_close(grid[-1], 3 * scales, atol=1e-5, rtol=1e-5)
        recovered = quantizer.encode(grid)
        assert torch.equal(recovered, indices)


def test_nonunit_scales_and_saturation() -> None:
    """Test both signs of the example in §2 and saturation beyond the endpoints."""
    quantizer = ZeroFSQ(num_channels=4)
    quantizer.scales.copy_(torch.tensor([0.25, 2.5, 4.0, 9.125]))
    frames = torch.tensor([[0.0, 1.0, 3.0, 4.0], [0.0, -1.0, -3.0, -4.0]]) * quantizer.scales
    indices = quantizer.encode(frames)
    assert indices.tolist() == [[12, 20, 24, 24], [12, 4, 0, 0]]
    restored = quantizer.decode(indices)
    expected = torch.tensor([[0.0, 1.0, 3.0, 3.0], [0.0, -1.0, -3.0, -3.0]]) * quantizer.scales
    torch.testing.assert_close(restored, expected, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_io(dtype: torch.dtype) -> None:
    """Quantization uses FP32 even for half-precision input near rounding boundaries."""
    quantizer = ZeroFSQ()
    quantizer.scales.copy_(torch.linspace(0.5, 4.0, 64))
    frames = torch.linspace(-4, 4, 1024).reshape(2, 8, 64).to(dtype)
    expected = quantizer.encode(frames.float())
    actual = quantizer.encode(frames)
    assert actual.dtype == torch.int64
    assert torch.equal(actual, expected)
    grid = quantizer.decode(expected)
    restored = quantizer.decode(actual, dtype=dtype)
    assert restored.dtype == dtype
    assert torch.equal(restored, grid.to(dtype))


def test_pink_calibration() -> None:
    """One seeded probe, a linear order statistic per channel, and a floor for silence."""
    latents = torch.zeros(1, 225, 3, dtype=torch.bfloat16)
    latents[0, 0] = torch.tensor([-10.0, 0.0, 0.0])
    latents[0, 1] = torch.tensor([5.0, 2.0, 0.0])
    latents[0, -1] = torch.tensor([0.0, -3.0, 0.0])
    model = Mock(device=torch.device("cpu"), dtype=torch.float32)
    model.encode.return_value = SimpleNamespace(latents=latents)
    quantizer = ZeroFSQ(num_channels=3)
    rng = torch.get_rng_state()
    probe = quantizer.calibrate_from_pink_noise(model, seed=17)
    model.encode.assert_called_once_with(probe, sample=False)
    assert probe.shape == (1, 1, 720_000)
    assert probe.std().item() == pytest.approx(0.08, abs=1e-6)
    assert torch.equal(rng, torch.get_rng_state())

    # Rank 223.776 interpolates between the two largest absolute observations.
    expected = torch.tensor([5 + 0.776 * 5, 2 + 0.776, 1e-5])
    torch.testing.assert_close(quantizer.scales, expected, atol=1e-5, rtol=1e-5)
    assert quantizer.scales.dtype == torch.float32
    assert quantizer.scales[-1] == 1e-5


def test_probe_filter_and_padding() -> None:
    """Check the spectral shape against the seeded white input and the codec dtype."""
    model = Mock(device=torch.device("cpu"), dtype=torch.float32)
    model.encode.return_value = SimpleNamespace(latents=torch.ones(1, 2, 4))
    quantizer = ZeroFSQ(num_channels=4)
    probe = quantizer.calibrate_from_pink_noise(model, duration_sec=0.2, seed=7)
    assert probe.shape == (1, 1, 6400)
    white = torch.randn(probe.shape, generator=torch.Generator().manual_seed(7))
    bins = [0, 12, 32, 320, 1600]
    response = torch.fft.rfft(probe)[0, 0, bins] / torch.fft.rfft(white)[0, 0, bins]
    expected = torch.tensor([80.0, 80.0, 120.0, 1200.0, 6000.0]).rsqrt()
    torch.testing.assert_close(response.real / response.real[0], expected / expected[0], atol=1e-5, rtol=1e-5)
    model.dtype = torch.bfloat16
    repeated = quantizer.calibrate_from_pink_noise(model, duration_sec=0.2, seed=7)
    assert torch.equal(repeated, probe.bfloat16())


@pytest.mark.parametrize("frames", [2, 4])
def test_calibration_layout(frames: int) -> None:
    """Handle unambiguous channels-first output and leave square native frames intact."""
    latents = torch.arange(frames * 4).reshape(1, frames, 4).float()
    model = Mock(device=torch.device("cpu"), dtype=torch.float32)
    model.encode.return_value = SimpleNamespace(latents=latents if frames == 4 else latents.transpose(1, 2))
    quantizer = ZeroFSQ(num_channels=4).bfloat16()
    quantizer.calibrate_from_pink_noise(model, duration_sec=0.2, percentile=1.0)
    torch.testing.assert_close(quantizer.state_dict()["scales"], latents[0, -1])


def test_invalid_calibration() -> None:
    """Bad codec outputs cannot replace the previous calibration."""
    model = Mock(device=torch.device("cpu"), dtype=torch.float32)
    quantizer = ZeroFSQ(num_channels=4)
    for latents in (torch.zeros(1, 3, 2), torch.full((1, 2, 4), torch.nan)):
        model.encode.return_value = SimpleNamespace(latents=latents)
        with pytest.raises(ValueError):
            quantizer.calibrate_from_pink_noise(model, duration_sec=0.2)
    assert quantizer.scales.tolist() == [1.0] * 4
