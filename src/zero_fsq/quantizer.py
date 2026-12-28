"""PyTorch implementation of the per-channel softsign grid in specification §2."""

import math

import torch


def _pink_noise(sr: int, duration_sec: float, target_rms: float, seed: int, device: torch.device) -> torch.Tensor:
    """Make a reproducible FP32 mono probe padded to whole 3,200-sample hops."""
    samples = int(sr * duration_sec)
    if sr <= 0 or samples <= 0 or not 0 < target_rms < math.inf:
        raise ValueError("Expected a positive sample rate, probe length and target standard deviation")
    n = ((samples + 3199) // 3200) * 3200
    generator = torch.Generator(device=device).manual_seed(seed)
    white = torch.randn(1, 1, n, generator=generator, device=device, dtype=torch.float32)

    # Filter amplitudes by 1/sqrt(f) for 1/f power, limiting the boost below 80 Hz.
    frequencies = torch.fft.rfftfreq(n, d=1.0 / sr, device=device, dtype=torch.float32)
    spectrum = torch.fft.rfft(white)
    filtered = spectrum * frequencies.clamp_min(80.0).sqrt().reciprocal()
    pink = torch.fft.irfft(filtered, n=n)
    return pink * (target_rms / (pink.std() + 1e-8))


def _probe_frames(latents: torch.Tensor, channels: int) -> torch.Tensor:
    """Return [frames, channels], preferring the native channels-last order for square inputs."""
    if latents.ndim == 3 and latents.shape[0] == 1 and latents.numel():
        if latents.shape[2] == channels:
            return latents[0]
        if latents.shape[1] == channels:
            return latents[0].T
    raise ValueError(f"Expected a single nonempty probe with {channels} latent channels")


class ZeroFSQ(torch.nn.Module):
    """Map continuous frames to channel-local indices and back.

    The persistent scales buffer starts at one. Load positive calibrated
    scales for the source codec before quantizing its latents.
    """

    def __init__(self, num_channels: int = 64, num_levels: int = 25, alpha: float = 0.75):
        """Set the channel count, grid size and compressed endpoint in (0, 1)."""
        super().__init__()
        if num_channels < 1 or num_levels < 2 or not 0 < alpha < 1:
            raise ValueError("Expected positive channels, at least two levels and 0 < alpha < 1")
        self.num_channels = num_channels
        self.num_levels = num_levels
        self.alpha = alpha
        self.register_buffer("scales", torch.ones(num_channels, dtype=torch.float32))

    @torch.no_grad()
    def calibrate_from_pink_noise(
        self,
        model: torch.nn.Module,
        sr: int = 24000,
        duration_sec: float = 30.0,
        percentile: float = 0.999,
        target_rms: float = 0.08,
        *,
        seed: int = 0,
    ) -> torch.Tensor:
        """Fit the scales and return the waveform sent to the encoder for fingerprinting.

        Supply an eval-mode codec with device, dtype and encode(..., sample=False)
        returning .latents in [1, frames, channels] order. Unambiguous channels-first
        output is also supported. As in §2, target_rms sets the standard deviation.
        The seed is local to this call.
        """
        if not 0 <= percentile <= 1:
            raise ValueError("Expected a percentile in [0, 1]")
        pink = _pink_noise(sr, duration_sec, target_rms, seed, model.device)
        probe = pink.to(dtype=model.dtype)
        encoded = model.encode(probe, sample=False)
        frames = _probe_frames(encoded.latents, self.num_channels)

        # Reduce over time only and keep the persistent buffer in FP32.
        magnitudes = frames.float().abs()
        if not torch.isfinite(magnitudes).all():
            raise ValueError("Nonfinite calibration latents")
        scales = torch.quantile(magnitudes, percentile, dim=0, interpolation="linear")
        self.scales = self.scales.float()
        self.scales.copy_(scales.clamp_min(1e-5))
        return probe

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        """Quantize [..., D] latents in FP32, returning int64 indices of the same shape."""
        if z.shape[-1:] != (self.num_channels,):
            raise ValueError(f"Expected {self.num_channels} channels on the final axis")
        # Clip in the compressed domain before rounding to the nearest grid point.
        z = z.float()
        scales = self.scales.to(device=z.device, dtype=torch.float32)
        compressed = z / (scales + z.abs())
        clipped = compressed.clamp(-self.alpha, self.alpha)
        normalized = (clipped + self.alpha) / (2 * self.alpha)
        return torch.round(normalized * (self.num_levels - 1)).long()

    def decode(self, indices: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Reconstruct [..., D] latents from local indices in [0, num_levels)."""
        if indices.shape[-1:] != (self.num_channels,):
            raise ValueError(f"Expected {self.num_channels} channels on the final axis")
        # Invert softsign on the FP32 grid before casting the reconstructed frame.
        scales = self.scales.to(device=indices.device, dtype=torch.float32)
        # Center before scaling to preserve symmetry at the two ends of the grid.
        centered = 2 * indices.float() - (self.num_levels - 1)
        grid = centered * (self.alpha / (self.num_levels - 1))
        reconstructed = scales * grid / (1 - grid.abs())
        return reconstructed.to(dtype=dtype)
