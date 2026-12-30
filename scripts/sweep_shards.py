"""Assign whole recordings to independent scorers and verify the union of their SQLite rows."""

import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.records import fingerprint
from scripts.sweep_results import initialize, tasks


def partition(clips: list[dict], workers: int) -> list[list[dict]]:
    """Assign longer clips first to the least loaded worker, breaking ties by manifest order and worker ID."""
    if not 1 <= workers <= len(clips):
        raise ValueError("Choose between one worker and the number of selected recordings")
    if len({clip["clip_id"] for clip in clips}) != len(clips):
        raise ValueError("Duplicate recording in frozen manifest")
    groups = [[] for _ in range(workers)]
    totals = [0] * workers
    for clip in sorted(clips, key=lambda item: -item["samples"]):
        worker = totals.index(min(totals))
        groups[worker].append(clip)
        totals[worker] += clip["samples"]
    return groups


def shard_key(key: str, worker: int, clips: list[dict]) -> str:
    """Bind a worker database to the run inputs, frozen artifacts and recording assignment."""
    ids = [clip["clip_id"] for clip in clips]
    return fingerprint([key, worker, ids])


def _verify(db: sqlite3.Connection, key: str, clips: list[dict], expected: set[tuple]) -> None:
    """Prove complete key coverage per assigned clip before copying any rows from this worker."""
    if db.execute("SELECT key FROM worker.run").fetchall() != [(key,)]:
        raise ValueError("Wrong worker assignment or stale run fingerprint")
    if (
        db.execute("SELECT * FROM worker.conditions ORDER BY name").fetchall()
        != db.execute("SELECT * FROM main.conditions ORDER BY name").fetchall()
    ):
        raise ValueError("Worker calibration mismatch")
    count = db.execute("SELECT count(*) FROM worker.scores").fetchone()[0]
    if count != len(clips) * len(expected):
        raise ValueError("Incomplete or unexpected worker rows")
    for clip in clips:
        saved = db.execute(
            "SELECT draw, level, condition FROM worker.scores WHERE clip_id=? AND domain=?",
            (clip["clip_id"], clip["domain"]),
        )
        if set(saved) != expected:
            raise ValueError("Incorrect recording or condition coverage")


def merge(directory: Path, key: str, groups: list[list[dict]], calibration: dict, config: dict) -> int:
    """Publish a complete database atomically. Worker files stay available for restart."""
    requested = tasks(config["levels"], config["draws"])
    expected = {(draw, level, condition.name) for draw, level, condition in requested}
    with TemporaryDirectory(dir=directory) as staging:
        target = Path(staging) / "scores.sqlite"
        with closing(sqlite3.connect(target, uri=True)) as db:
            initialize(db, key, calibration)
            for index, clips in enumerate(groups):
                source = directory / f"worker-{index}.sqlite"
                if not source.is_file():
                    raise ValueError(f"Missing worker database: {source}")
                db.execute("ATTACH DATABASE ? AS worker", (source.resolve().as_uri() + "?mode=ro",))
                # Validate and copy in the same snapshot. Never silently replace duplicate keys.
                with db:
                    db.execute("BEGIN")
                    identity = shard_key(key, index, clips)
                    _verify(db, identity, clips, expected)
                    db.execute("INSERT INTO main.scores SELECT * FROM worker.scores")
                db.execute("DETACH DATABASE worker")
            total = db.execute("SELECT count(*) FROM scores").fetchone()[0]
        target.replace(directory / "scores.sqlite")
    return total
