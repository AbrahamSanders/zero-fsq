"""PyTorch implementation of the per-channel softsign grid in specification §2."""

import torch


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
