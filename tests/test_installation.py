"""Check the installed distribution and its dependency boundary."""

from importlib.metadata import metadata

import torch
from packaging.requirements import Requirement

from zero_fsq import ZeroFSQ


def test_core_installation() -> None:
    """The core package imports without scripts or experimental dependencies."""
    package = metadata("zero-fsq")
    assert set(package.get_all("Provides-Extra", [])) == {"dev", "experiments"}
    requirements = [Requirement(line) for line in package.get_all("Requires-Dist", [])]
    core = [req for req in requirements if req.marker is None or req.marker.evaluate({"extra": ""})]
    assert core == [Requirement("torch>=2.0")]


def test_public_import() -> None:
    """Smoke-test the installed public class with unit scales and one frame."""
    quantizer = ZeroFSQ(num_channels=4)
    frame = torch.tensor([[0.0, 1.0, 3.0, 4.0]])
    indices = quantizer.encode(frame)
    assert indices.tolist() == [[12, 20, 24, 24]]
    restored = quantizer.decode(indices)
    expected = torch.tensor([[0.0, 1.0, 3.0, 3.0]])
    torch.testing.assert_close(restored, expected, atol=1e-5, rtol=1e-5)
