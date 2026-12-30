"""CPU-only checks for assigning, resuming and merging recording shards."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from scripts.reconstruction import MAIN, SAMPLED
from scripts.sweep_results import initialize, tasks
from scripts.sweep_shards import merge, partition, shard_key


def _clips() -> list[dict]:
    """Use unequal lengths and one tie to exercise stable load balancing."""
    return [{"clip_id": str(i), "samples": size, "domain": "speech"} for i, size in enumerate((4, 6, 10, 6, 2))]


def test_partition() -> None:
    """Keep recordings whole and make the same decision when two workers are equally loaded."""
    clips = _clips()
    groups = partition(clips, 2)
    assert groups == [[clips[2], clips[0]], [clips[1], clips[3], clips[4]]]
    assert partition(clips, 2) == groups
    with pytest.raises(ValueError, match="Duplicate"):
        partition(clips + clips[:1], 2)
    for invalid in (0, 6):
        with pytest.raises(ValueError, match="worker"):
            partition(clips, invalid)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("UPDATE run SET key = 'stale'", "fingerprint"),
        ("UPDATE conditions SET scales_sha256 = 'stale'", "calibration"),
        ("DELETE FROM scores WHERE draw = 1", "Incomplete"),
        ("UPDATE scores SET clip_id = '2' WHERE clip_id = '1'", "coverage"),
        ("UPDATE scores SET level = 26 WHERE draw = 1", "coverage"),
    ],
)
def test_merge(run_dir: Path, change: str, message: str) -> None:
    """Reject incomplete or foreign rows without replacing the previous good database."""
    groups = partition(_clips(), 2)
    config = {"levels": [25], "draws": 1}
    calibration = {"scales": {c.source: [1.0] for c in MAIN + SAMPLED}}
    requested = tasks([25], 1)
    for index, clips in enumerate(groups):
        identity = shard_key("run", index, clips)
        path = run_dir / f"worker-{index}.sqlite"
        with closing(sqlite3.connect(path)) as db, db:
            initialize(db, identity, calibration)
            rows = [
                (
                    clip["clip_id"],
                    draw,
                    level,
                    condition.name,
                    "speech",
                    condition.overlaps("speech"),
                    7.0,
                    6.0,
                    -1.0,
                    None,
                    None,
                    None,
                )
                for clip in clips
                for draw, level, condition in requested
            ]
            db.executemany("INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)

    assert merge(run_dir, "run", groups, calibration, config) == 5 * 45
    good = (run_dir / "scores.sqlite").read_bytes()
    with closing(sqlite3.connect(run_dir / "worker-1.sqlite")) as db, db:
        db.execute(change)
    with pytest.raises(ValueError, match=message):
        merge(run_dir, "run", groups, calibration, config)
    assert (run_dir / "scores.sqlite").read_bytes() == good
