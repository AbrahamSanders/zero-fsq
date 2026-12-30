"""CPU checks for §4 matched ranges, the preliminary reference and score accounting."""

import sqlite3
from contextlib import closing

import pytest
import torch

from scripts.reconstruction import (
    MAIN,
    POINT,
    RADII,
    SAMPLED,
    SCALE,
    SHAPE,
    Condition,
    quantize,
    real_scales,
    si_sdr,
)
from scripts.sweep_results import aggregate, initialize, missing
from zero_fsq import ZeroFSQ


def test_si_sdr() -> None:
    """Amplitude and offset cancel. A known orthogonal error costs exactly 6 dB when doubled."""
    reference = torch.tensor([1.0, -1, 1, -1])
    noise = torch.tensor([1.0, 1, -1, -1])
    control = reference + noise
    estimates = torch.stack([control, -3 * control + 4, reference + 2 * noise])
    scores = si_sdr(estimates, reference)
    original = si_sdr(control, reference)
    torch.testing.assert_close(scores - original, torch.tensor([0.0, 0, -6.0206]))
    with pytest.raises(ValueError, match="aligned"):
        si_sdr(estimates[..., :-1], reference)


@pytest.mark.parametrize("radius", RADII)
def test_matched_ranges(radius: int) -> None:
    """Check every clipped endpoint, even and odd zero behavior and ordering across all 62 L."""
    scales = torch.tensor([0.5, 1, 4])
    bound = radius * scales
    inputs = torch.stack([-2 * bound, -bound, torch.zeros_like(bound), bound, 2 * bound])
    expected = torch.stack([-bound, -bound, bound, bound])
    for level in range(3, 65):
        for shape in ("linear", "softsign", "tanh"):
            condition = Condition("pink", shape, radius)
            indices, values = quantize(inputs, scales, condition, level)
            assert torch.isfinite(values).all() and (values.diff(dim=0) >= 0).all()
            assert indices[:2].eq(0).all() and indices[-2:].eq(level - 1).all()
            torch.testing.assert_close(values[[0, 1, 3, 4]], expected, atol=1e-6, rtol=1e-6)
            assert bool(values[2].eq(0).all()) == bool(level % 2)


def test_references() -> None:
    """Match preliminary linear r=1 and the S02 implementation, including ties."""
    z = torch.linspace(-4, 4, 257)[:, None].expand(-1, 3)
    scales = torch.tensor([0.5, 1, 2])
    for levels in (4, 25, 64):
        codes, restored = quantize(z, scales, Condition("pink", "linear", 1), levels)
        norm = (torch.clamp(z, -scales, scales) + scales) / (2 * scales)
        indices = torch.round(norm * (levels - 1))
        expected = (indices / (levels - 1) * 2 - 1) * scales
        assert torch.equal(codes, indices) and torch.equal(restored, expected)

        quantizer = ZeroFSQ(3, levels)
        quantizer.scales.copy_(scales)
        indices = quantizer.encode(z)
        expected = quantizer.decode(indices)
        codes, restored = quantize(z, scales, POINT, levels)
        assert torch.equal(codes, indices) and torch.equal(restored, expected)


def test_calibration_and_overlap() -> None:
    """Use a pooled frame quantile and mark only real sources containing the clip."""
    frames = torch.tensor([[[0, -1], [0, 2]], [[0, 3], [0, -4]]])
    scales = real_scales(frames)
    torch.testing.assert_close(scales, torch.tensor([1e-5, 3.997]))
    assert {g.source for g in MAIN + SAMPLED if g.overlaps("music")} == {"music", "pooled", "sampled-real"}


def test_paired_results() -> None:
    """Resume a partial level, preserving unique keys and population statistics."""
    assert len(MAIN) == len(set(MAIN)) == 42
    assert len(SCALE) == 30 and len(SHAPE) == 15
    transforms = {"linear", "softsign", "tanh"}
    assert set(SCALE) & set(SHAPE) == {Condition("pink", shape, 3) for shape in transforms}
    for shape in transforms:
        assert {c.source for c in SCALE if c.shape == shape and c.radius == 3} == {
            "pink",
            "pooled",
            "speech",
            "music",
            "environmental",
            "c=0.5",
            "c=1",
            "c=2",
            "c=4",
            "c=8",
        }
    calibration = {"scales": {g.source: [1.0] for g in MAIN + SAMPLED}}
    with closing(sqlite3.connect(":memory:")) as db:
        initialize(db, "key", calibration)
        for clip, delta in (("a", -1.0), ("b", -3.0)):
            tasks = missing(db, clip, [25, 26], 2)
            assert len(tasks) == 90 and (0, 25, POINT) in tasks
            row = (clip, 0, 25, POINT.name, "speech", False, 10, 10 + delta, delta, 0, 0, 0)
            with db:
                db.execute("INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", row)
        initialize(db, "key", calibration)
        tasks = missing(db, "a", [25, 26], 2)
        assert len(tasks) == 89 and (0, 25, POINT) not in tasks and (1, 25, POINT) in tasks
        (summary,) = aggregate(db)
        assert (summary["count"], summary["mean_db"], summary["sd_db"]) == (2, -2, 1)
        with pytest.raises(ValueError, match="Stale"):
            initialize(db, "changed", calibration)
