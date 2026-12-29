"""Opt-in, offline end-to-end reconstruction checks with the frozen VibeVoice weights."""

import csv
import io
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from scripts import audioset, sweep
from scripts.audioset import DOMAINS, read_audio
from scripts.calibrate import calibrate
from scripts.codec import HOP, SAMPLE_RATE, load_codec
from scripts.reconstruction import MAIN, POINT, SAMPLED, quantize, real_scales
from scripts.records import fingerprint
from scripts.sweep_cache import decode_scores, draw_seeds

pytestmark = pytest.mark.integration


def _fixtures() -> list[dict]:
    """Make three short stereo FLACs at 48 kHz, each with a partial final codec hop."""
    import soundfile as sf

    data = []
    time = np.arange(4 * HOP) / 48000
    for i, domain in enumerate(DOMAINS):
        wave = np.sin(time * (i + 1) * 1300) * 0.05
        stereo = np.stack((wave, wave / 2), axis=1)
        file = io.BytesIO()
        sf.write(file, stereo, 48000, format="FLAC")
        data.append({"video_id": domain, "labels": [domain], "audio": {"bytes": file.getvalue()}})
    return data


def _results(directory: Path) -> list[tuple]:
    """Read in primary-key order to compare independent resumptions exactly."""
    with closing(sqlite3.connect(directory / "scores.sqlite")) as db:
        return db.execute("SELECT * FROM scores ORDER BY clip_id, draw, level, condition").fetchall()


def test_resume_sweep(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Interrupt after one commit and compare all saved scores, tables and calibrations."""
    fixtures = _fixtures()
    monkeypatch.setattr(audioset, "REPO", "fixture")
    monkeypatch.setattr(audioset, "REVISION", "1")
    monkeypatch.setattr(audioset, "load_domains", lambda: {name: name for name in DOMAINS})
    stream = Mock(side_effect=lambda seed, pilot: (row for row in fixtures))
    monkeypatch.setattr(audioset, "stream_rows", stream)
    codec = load_codec(local_files_only=True)
    monkeypatch.setattr("scripts.calibrate.load_codec", lambda: codec)
    monkeypatch.setattr(sweep, "load_codec", lambda device: codec)
    calibration_dir = run_dir / "s02"
    pink = calibrate(calibration_dir, seed=2)
    samples = 2 * HOP - 17
    options = dict(
        seconds=samples / SAMPLE_RATE,
        calibration_dir=calibration_dir,
        levels=(4, 25, 64),
        seed=11,
        draws=2,
        batch_size=12,
    )
    full, resumed = run_dir / "full", run_dir / "resumed"
    result = sweep.run_sweep(full, **options)
    assert result["new_main"] == 3 * 3 * 24
    assert result["new_sampled"] == 3 * 2 * 3

    # Interrupt after the first durable batch. Resume must not re-read the dataset.
    original = sweep._batch
    with monkeypatch.context() as patch:

        def interrupt(*args):
            """Raise on the second decode, leaving half the first level committed."""
            if _results(resumed):
                raise KeyboardInterrupt
            return original(*args)

        patch.setattr(sweep, "_batch", interrupt)
        with pytest.raises(KeyboardInterrupt):
            sweep.run_sweep(resumed, **options)
    assert len(_results(resumed)) == 12
    stream.side_effect = AssertionError("resume opened the dataset")
    again = sweep.run_sweep(resumed, **options)
    assert again["new_main"] == 216 - 12
    rows = _results(resumed)
    assert rows == _results(full)
    for name in ("manifest.json", "scale.csv", "shape.csv", "diagnostics.csv"):
        assert (full / name).read_bytes() == (resumed / name).read_bytes()
    for name in ("scale.png", "shape.png"):
        assert (resumed / name).read_bytes().startswith(b"\x89PNG")
    for name, count in (("scale", 90), ("shape", 135), ("diagnostics", 12)):
        with (resumed / f"{name}.csv").open() as file:
            assert len(list(csv.DictReader(file))) == count

    # Recompute controls and all sampled results directly from the cached paired draws.
    record = json.loads((resumed / "run.json").read_text())
    manifest = json.loads((resumed / "manifest.json").read_text())
    calibration = json.loads((resumed / "calibration.json").read_text())
    assert record["state"]["manifest"] == fingerprint(manifest)
    assert record["state"]["calibration"] == fingerprint(calibration)
    assert record["state"]["complete"]
    assert manifest["samples"] == dict.fromkeys(DOMAINS, samples)
    assert calibration["scales"]["pink"] == pink.scales.tolist()
    assert len(calibration["probe_checks"]) == 5
    assert calibration["probe_checks"]["sd_0.08"]["delta_from_s02"] == [0.0] * 64
    for clip in manifest["clips"]:
        clip_id = clip["clip_id"]
        assert clip["decoded_samples"] == 2 * HOP
        reference = read_audio(resumed / "audio", clip)
        assert reference.abs().max().item() == pytest.approx(0.0375, abs=1e-4)
        item = torch.load(resumed / "latents" / f"{clip_id}.pt", weights_only=True)
        assert item["seeds"] == draw_seeds(11, clip_id, 2)
        z = item["latents"]
        assert z.shape == (3, 2, 64) and not torch.equal(z[1], z[2])
        assert real_scales(z[0]).tolist() == calibration["scales"][clip["domain"]]
        controls = decode_scores(codec, z, reference)
        saved = {(r[1], r[2], r[3]): r for r in rows if r[0] == clip_id}
        assert all((0, level, grid.name) in saved for level in options["levels"] for grid in MAIN)
        assert saved[0, 25, POINT.name][10:] == (0.0, 0.0)
        frames = []
        for draw in (1, 2):
            for grid in SAMPLED:
                scale = torch.tensor(calibration["scales"][grid.source])
                _, values = quantize(z[draw], scale, grid, 25)
                frames.append(values)
                row = saved[draw, 25, grid.name]
                assert row[6] == controls[draw] and row[8] == row[7] - row[6]
        batch = torch.stack(frames)
        scores = decode_scores(codec, batch, reference)
        assert scores == [saved[d, 25, g.name][7] for d in (1, 2) for g in SAMPLED]

    # Never merge scores after changes to the request, a frozen input or the S02 files.
    with pytest.raises(ValueError, match="Stale"):
        sweep.run_sweep(resumed, **(options | {"seed": 12}))
    latent_path = resumed / "latents" / f"{clip_id}.pt"
    latent_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="latent"):
        sweep.run_sweep(resumed, **options)
    (resumed / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest"):
        sweep.run_sweep(resumed, **options)
    (calibration_dir / "quantizer.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="S02"):
        sweep.run_sweep(full, **options)
