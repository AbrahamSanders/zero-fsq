"""The two matched reconstruction sweeps in §4 and the paired VAE diagnostics."""

import math
from dataclasses import dataclass

import torch

from scripts.audioset import DOMAINS
from zero_fsq import ZeroFSQ


@dataclass(frozen=True)
class Condition:
    """One scale source, transform and range multiplier, evaluated at multiple level counts."""

    source: str
    shape: str = "softsign"
    radius: int = 3

    @property
    def name(self) -> str:
        """Stable result key and legend label."""
        return f"{self.source}/{self.shape}/{self.radius}"

    def overlaps(self, domain: str) -> bool:
        """Real pooled calibrations and the matching domain include this clip."""
        return self.source in (domain, "pooled", "sampled-real")


CONSTANTS = (0.5, 1, 2, 4, 8)
RADII = (1, 2, 3, 4, 6)
TRANSFORMS = ("linear", "softsign", "tanh")
SOURCES = ("pink", "pooled", *DOMAINS, *(f"c={c}" for c in CONSTANTS))
POINT = Condition("pink")
SCALE = [Condition(source, shape, 3) for shape in TRANSFORMS for source in SOURCES]
SHAPE = [Condition("pink", shape, r) for shape in TRANSFORMS for r in RADII]
MAIN = list(dict.fromkeys(SCALE + SHAPE))
SAMPLED = [POINT, Condition("sampled-pink"), Condition("sampled-real")]


def quantize(
    z: torch.Tensor, scales: torch.Tensor, condition: Condition, levels: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return integer indices and FP32 reconstruction for [..., channels] latents."""
    r = condition.radius
    b = r / (1 + r)
    z = z.float()
    if condition.shape == "softsign":
        quantizer = ZeroFSQ(scales.numel(), levels, b)
        quantizer.scales = scales
        indices = quantizer.encode(z)
        values = quantizer.decode(indices)
        return indices, values

    # Keep the original linear reference's operation order, including at rounding ties.
    if condition.shape == "linear":
        bound = r * scales
        clipped = z.clamp(-bound, bound)
        norm = (clipped + bound) / (2 * bound)
        indices = (norm * (levels - 1)).round()
        values = (indices / (levels - 1) * 2 - 1) * bound
    elif condition.shape == "tanh":
        a = math.atanh(b) / r
        q = torch.tanh(a * (z / scales)) / b
        norm = (q.clamp(-1, 1) + 1) / 2
        indices = (norm * (levels - 1)).round()
        q_hat = 2 * indices / (levels - 1) - 1
        values = scales * torch.atanh(b * q_hat) / a
    else:
        raise ValueError(f"Unknown transform {condition.shape}")
    return indices.long(), values


def real_scales(frames: torch.Tensor) -> torch.Tensor:
    """Fit §2 scales over all frames and, if present, all draws, keeping channels separate."""
    magnitudes = frames.reshape(-1, frames.shape[-1]).float().abs()
    scales = torch.quantile(magnitudes, 0.999, dim=0, interpolation="linear")
    if not torch.isfinite(scales).all():
        raise ValueError("Nonfinite calibration scales")
    return scales.clamp_min(1e-5)


def si_sdr(estimate: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Zero-mean SI-SDR in dB over the last axis of already aligned waveforms.

    Adapted from docs/specs/si_sdri.py. Preserve one value per reconstruction.
    The caller excludes invalid and constant references before encoding.
    """
    if estimate.shape[-1] != reference.shape[-1]:
        raise ValueError("Expected aligned waveforms")
    eps = 1e-8
    est = estimate.float()
    ref = reference.float()
    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)

    # Project each centered estimate onto the same centered original.
    alpha = (est * ref).sum(dim=-1, keepdim=True) / (ref.square().sum(dim=-1, keepdim=True) + eps)
    target = alpha * ref
    residual = est - target
    ratio = (target.square().sum(dim=-1) + eps) / (residual.square().sum(dim=-1) + eps)
    return 10 * torch.log10(ratio)
