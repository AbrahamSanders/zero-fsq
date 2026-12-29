"""Durable reconstruction rows, per-domain aggregates and matched comparison figures."""

import csv
import math
import sqlite3
from pathlib import Path

from scripts.audioset import DOMAINS
from scripts.reconstruction import MAIN, POINT, RADII, SAMPLED, SCALE, SHAPE, Condition
from scripts.records import fingerprint


def initialize(db: sqlite3.Connection, key: str, calibration: dict) -> None:
    """Bind each condition to its exact scales and each database to one frozen run."""
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS run (key TEXT PRIMARY KEY)")
        db.execute("""CREATE TABLE IF NOT EXISTS grids (
            name TEXT PRIMARY KEY, source TEXT, transform TEXT, radius INTEGER, scales_sha256 TEXT)""")
        db.execute("""CREATE TABLE IF NOT EXISTS scores (
            clip_id TEXT, draw INTEGER, level INTEGER, condition TEXT, domain TEXT, in_sample INTEGER,
            continuous_db REAL NOT NULL, quantized_db REAL NOT NULL, delta_db REAL NOT NULL,
            outside_fraction REAL, mean_abs_displacement REAL, changed_fraction REAL,
            PRIMARY KEY (clip_id, draw, level, condition),
            FOREIGN KEY (condition) REFERENCES grids(name)) WITHOUT ROWID""")
        grids = []
        for grid in dict.fromkeys(MAIN + SAMPLED):
            digest = fingerprint(calibration["scales"][grid.source])
            grids.append((grid.name, grid.source, grid.shape, grid.radius, digest))
        if db.execute("SELECT count(*) FROM run").fetchone()[0] == 0:
            db.execute("INSERT INTO run VALUES (?)", (key,))
            db.executemany("INSERT INTO grids VALUES (?,?,?,?,?)", grids)
        if (
            db.execute("SELECT key FROM run").fetchall() != [(key,)]
            or sorted(grids) != db.execute("SELECT * FROM grids ORDER BY name").fetchall()
        ):
            raise ValueError("Stale result table or calibration")


def missing(db: sqlite3.Connection, clip_id: str, levels: list[int], draws: int) -> list[tuple[int, int, Condition]]:
    """Look up one clip at a time, including partially committed levels on restart."""
    saved = db.execute("SELECT draw, level, condition FROM scores WHERE clip_id=?", (clip_id,))
    done = set(saved)
    requested = [(0, level, grid) for level in levels for grid in MAIN]
    requested += [(draw, 25, grid) for draw in range(1, draws + 1) for grid in SAMPLED]
    pending = [task for task in requested if (task[0], task[1], task[2].name) not in done]
    if len(done) + len(pending) != len(requested):
        raise ValueError("Unexpected saved condition")
    return pending


class _PopulationSD:
    """Use Welford's update to compute population SD without loading entire groups."""

    def __init__(self) -> None:
        """Start an empty group."""
        self.count = 0
        self.mean = self.m2 = 0.0

    def step(self, value: float) -> None:
        """Add one SI-SDR difference in dB."""
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    def finalize(self) -> float:
        """Divide by the full observation count."""
        return math.sqrt(self.m2 / self.count)


def aggregate(db: sqlite3.Connection) -> list[dict]:
    """Summarize persisted differences by domain, grid, L and evaluation mode."""
    db.create_aggregate("population_sd", 1, _PopulationSD)
    result = db.execute("""
        SELECT domain, level, condition, draw > 0 AS sampled, in_sample,
               count(*) AS count, avg(delta_db) AS mean_db, population_sd(delta_db) AS sd_db,
               avg(outside_fraction) AS outside_fraction,
               avg(mean_abs_displacement) AS mean_abs_displacement,
               avg(changed_fraction) AS changed_fraction
          FROM scores
         GROUP BY domain, level, condition, sampled, in_sample
         ORDER BY domain, level, condition, sampled
    """)
    fields = [column[0] for column in result.description]
    return [dict(zip(fields, row, strict=True)) for row in result]


def _plot(directory: Path, family: str, rows: list[dict], grids: list[Condition]) -> None:
    """Draw the same grid colors in all domains and mark the chosen level on every curve."""
    from matplotlib.figure import Figure

    # Large losses at very low L can hide the differences near the chosen point.
    levels = sorted({row["level"] for row in rows})
    detail = [level for level in levels if 16 <= level <= 40]
    panels = [levels, detail] if len(detail) > 2 and detail != levels else [levels]
    fig = Figure(figsize=(14, 4.3 * len(panels) + 1), layout="constrained")
    axes = fig.subplots(len(panels), 3, sharey="row", squeeze=False)
    for col, domain in enumerate(DOMAINS):
        axes[0, col].set_title(domain.capitalize())
        for i, grid in enumerate(grids):
            group = [r for r in rows if r["condition"] == grid.name and r["domain"] == domain]
            means = {r["level"]: r["mean_db"] for r in group}
            if family == "scale":
                label, style, color = grid.source, "-", f"C{i}"
            else:
                label = f"{grid.shape} r={grid.radius}"
                style = {"linear": "--", "softsign": "-", "tanh": "-."}[grid.shape]
                color = f"C{RADII.index(grid.radius)}"
            for ax, region in zip(axes[:, col], panels, strict=True):
                ax.plot(
                    region,
                    [means[level] for level in region],
                    label=label,
                    color=color,
                    linestyle=style,
                    linewidth=2.3 if grid == POINT else 1.3,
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
    fig.suptitle("Scale source · softsign r=3" if family == "scale" else "Transform and range · S02 pink scales")
    fig.savefig(directory / f"{family}.png", dpi=140)


def report(directory: Path, db: sqlite3.Connection) -> None:
    """Reuse the S02 point in both main tables and in the L=25 diagnostics."""
    summaries = aggregate(db)
    main = [r for r in summaries if not r["sampled"]]
    for family, grids in (("scale", SCALE), ("shape", SHAPE), ("diagnostics", SAMPLED)):
        if family == "diagnostics":
            rows = [r for r in summaries if r["sampled"] or (r["level"] == 25 and r["condition"] == POINT.name)]
        else:
            names = {grid.name for grid in grids}
            rows = [r for r in main if r["condition"] in names]
            _plot(directory, family, rows, grids)
        with (directory / f"{family}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
