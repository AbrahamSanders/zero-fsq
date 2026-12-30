"""Durable reconstruction rows, per-domain aggregates and matched comparison figures."""

import csv
import sqlite3
from itertools import groupby
from pathlib import Path

import numpy as np

from scripts.audioset import DOMAINS
from scripts.reconstruction import MAIN, POINT, RADII, SAMPLED, SCALE, SHAPE, TRANSFORMS, Condition
from scripts.records import fingerprint


def initialize(db: sqlite3.Connection, key: str, calibration: dict) -> None:
    """Bind each condition to its exact scales and each database to one frozen run."""
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS run (key TEXT PRIMARY KEY)")
        db.execute("""CREATE TABLE IF NOT EXISTS conditions (
            name TEXT PRIMARY KEY, source TEXT, transform TEXT, radius INTEGER, scales_sha256 TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS scores (
            clip_id TEXT, draw INTEGER, level INTEGER, condition TEXT, domain TEXT, in_sample INTEGER,
            continuous_db REAL NOT NULL, quantized_db REAL NOT NULL, delta_db REAL NOT NULL,
            outside_fraction REAL, mean_abs_displacement REAL, changed_fraction REAL,
            PRIMARY KEY (clip_id, draw, level, condition),
            FOREIGN KEY (condition) REFERENCES conditions(name)) WITHOUT ROWID""")
        conditions = []
        for condition in dict.fromkeys(MAIN + SAMPLED):
            digest = fingerprint(calibration["scales"][condition.source])
            conditions.append((condition.name, condition.source, condition.shape, condition.radius, digest))
        if db.execute("SELECT count(*) FROM run").fetchone()[0] == 0:
            db.execute("INSERT INTO run VALUES (?)", (key,))
            db.executemany("INSERT INTO conditions VALUES (?,?,?,?,?)", conditions)
        if (
            db.execute("SELECT key FROM run").fetchall() != [(key,)]
            or sorted(conditions) != db.execute("SELECT * FROM conditions ORDER BY name").fetchall()
        ):
            raise ValueError("Stale result table or calibration")


def tasks(levels: list[int], draws: int) -> list[tuple[int, int, Condition]]:
    """List every requested reconstruction for one clip, with the deterministic encoding at index zero."""
    requested = [(0, level, condition) for level in levels for condition in MAIN]
    requested += [(draw, 25, condition) for draw in range(1, draws + 1) for condition in SAMPLED]
    return requested


def missing(db: sqlite3.Connection, clip_id: str, levels: list[int], draws: int) -> list[tuple[int, int, Condition]]:
    """Look up one clip at a time, including partially committed levels on restart."""
    saved = db.execute("SELECT draw, level, condition FROM scores WHERE clip_id=?", (clip_id,))
    done = set(saved)
    requested = tasks(levels, draws)
    pending = [task for task in requested if (task[0], task[1], task[2].name) not in done]
    if len(done) + len(pending) != len(requested):
        raise ValueError("Unexpected saved condition")
    return pending


def aggregate(db: sqlite3.Connection) -> list[dict]:
    """Compute NumPy population statistics over all scores, loading one group at a time."""
    result = db.execute("""
        SELECT domain, level, condition, draw > 0 AS sampled, in_sample,
               delta_db, outside_fraction, mean_abs_displacement, changed_fraction
          FROM scores
         ORDER BY domain, level, condition, sampled, in_sample, clip_id, draw
    """)
    fields = [column[0] for column in result.description]
    summaries = []
    for key, group in groupby(result, key=lambda row: row[:5]):
        values = np.asarray([row[5:] for row in group], dtype=np.float64)
        deltas = values[:, 0]
        summary = dict(zip(fields[:5], key, strict=True))
        summary.update(count=len(deltas), mean_db=deltas.mean(), sd_db=deltas.std(ddof=0))
        # Only the L=25 baseline and sampled comparisons have displacement metrics.
        for name, column in zip(fields[6:], values[:, 1:].T, strict=True):
            summary[name] = None if np.isnan(column).all() else column.mean()
        summaries.append(summary)
    return summaries


def _plot(directory: Path, family: str, rows: list[dict], conditions: list[Condition]) -> None:
    """Draw the same condition colors in all domains and mark the chosen level on every curve."""
    from matplotlib.figure import Figure

    # Large losses at very low L can hide the differences near the chosen point.
    levels = sorted({row["level"] for row in rows})
    detail = [level for level in levels if 16 <= level <= 40]
    panels = [levels, detail] if len(detail) > 2 and detail != levels else [levels]
    fig = Figure(figsize=(14, 4.3 * len(panels) + 1), layout="constrained")
    axes = fig.subplots(len(panels), 3, sharey="row", squeeze=False)
    for col, domain in enumerate(DOMAINS):
        axes[0, col].set_title(domain.capitalize())
        for i, condition in enumerate(conditions):
            group = [r for r in rows if r["condition"] == condition.name and r["domain"] == domain]
            means = {r["level"]: r["mean_db"] for r in group}
            if family != "shape":
                label, style, color = condition.source, "-", f"C{i}"
            else:
                label = f"{condition.shape} r={condition.radius}"
                style = {"linear": "--", "softsign": "-", "tanh": "-."}[condition.shape]
                color = f"C{RADII.index(condition.radius)}"
            for ax, region in zip(axes[:, col], panels, strict=True):
                ax.plot(
                    region,
                    [means[level] for level in region],
                    label=label,
                    color=color,
                    linestyle=style,
                    linewidth=2.3 if condition == POINT else 1.3,
                    marker="o",
                    markersize=4,
                    markevery=[region.index(25)],
                )
    for row, region in zip(axes, panels, strict=True):
        row[0].set_ylabel("Mean SI-SDR change (dB)")
        for ax in row:
            ax.axvline(25, color="0.55", linestyle=":", linewidth=1)
            ax.axhline(0, color="0.8", linewidth=0.8)
            ax.grid(alpha=0.15)
            ax.set_xticks(sorted({min(region), 25, max(region)} | {x for x in (8, 16, 32, 48) if x in region}))
    fig.supxlabel("Levels (L)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center", frameon=False, fontsize=9)
    title = (
        "Transform and range · S02 pink scales" if family == "shape" else f"Scale source · {conditions[0].shape} r=3"
    )
    fig.suptitle(title)
    fig.savefig(directory / f"{family}.png", dpi=140)


def report(directory: Path, db: sqlite3.Connection) -> None:
    """Reuse all three shared pink conditions and the deterministic diagnostic baseline."""
    summaries = aggregate(db)
    main = [r for r in summaries if not r["sampled"]]
    for family, conditions in (("scale", SCALE), ("shape", SHAPE), ("diagnostics", SAMPLED)):
        if family == "diagnostics":
            rows = [r for r in summaries if r["sampled"] or (r["level"] == 25 and r["condition"] == POINT.name)]
        else:
            names = {condition.name for condition in conditions}
            rows = [r for r in main if r["condition"] in names]
            if family == "scale":
                for shape in TRANSFORMS:
                    subset = [c for c in conditions if c.shape == shape]
                    _plot(directory, f"scale_{shape}", rows, subset)
            else:
                _plot(directory, family, rows, conditions)
        with (directory / f"{family}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
