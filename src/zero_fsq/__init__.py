"""Training-free per-channel scalar quantization for PyTorch."""

from .quantizer import ZeroFSQ, ZeroFSQConfig

__all__ = ["ZeroFSQ", "ZeroFSQConfig"]
