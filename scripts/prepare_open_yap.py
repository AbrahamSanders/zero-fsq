"""Audit the full Open Yap delivery, split by source and optionally write the S04 mirror."""

import argparse
import json
import random
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import networkx as nx
import soundfile as sf

from scripts import RUNS_DIR
from scripts.codec import HOP, SAMPLE_RATE
from scripts.open_yap import SCHEMA, SPLITTER, inventory, materialize, read_source
from scripts.records import RunInputs, check_run_directory, fingerprint, load_run, save_run

DATA = RUNS_DIR.parent / "data" / "open-yap-1k"
HOLDOUT = 0.05


def _audit(data: Path, groups: dict, rate: int, excluded: list[dict]) -> list[dict]:
    """Keep compact per-source audit rows in memory and private text in the data tree."""
    rows = []
    for source, parts in sorted(groups.items()):
        names = [part["conversation_id"] for part in parts]
        try:
            timeline = read_source(data, parts, rate)
        except (KeyError, TypeError, ValueError, sf.LibsndfileError) as exc:
            if isinstance(exc, KeyError):
                reason = f"missing {exc.args[0]}"
            elif isinstance(exc, TypeError):
                reason = "invalid field type"
            elif isinstance(exc, sf.LibsndfileError):
                reason = "unreadable track"
            else:
                reason = str(exc)
            excluded.append(dict(source_id=source, conversations=names, reason=reason))
            continue

        tracks = timeline["words"].values()
        folder = timeline["parts"][0]["conversation_id"]
        rows.append(
            dict(
                source_id=source,
                conversations=[part["conversation_id"] for part in timeline["parts"]],
                speakers=timeline["speakers"],
                summary_id=fingerprint(timeline["conversation_summary"]),
                timeline_id=fingerprint(timeline),
                timeline=f"processed/{folder}/timeline.json",
                valid_samples=timeline["valid_samples"],
                frames=timeline["num_frames"],
                words=sum(map(len, tracks)),
                fillers=sum(w["type"] == "filler" for words in tracks for w in words),
                punctuated_words=timeline["punctuated_words"],
                placeholders=timeline["placeholders"],
                sentences=len(timeline["sentences"]),
                collisions=timeline["collisions"],
            )
        )
    return rows


def _holdout(groups: list[list[dict]], target: float, seed: int) -> tuple[set[str], float]:
    """Try seeded group orders, retaining the closest duration and its error in samples."""
    rng = random.Random(seed)
    weighted = [(sum(row["valid_samples"] for row in group), group) for group in groups]
    best = set()
    error = float("inf")
    for _ in range(32):
        rng.shuffle(weighted)
        selected = set()
        remaining = target
        for size, group in weighted:
            if abs(remaining - size) < abs(remaining):
                selected.update(row["source_id"] for row in group)
                remaining -= size
        if not selected:
            # Small fixtures may have no group smaller than twice the target.
            size, group = min(weighted, key=lambda pair: pair[0])
            selected.update(row["source_id"] for row in group)
            remaining -= size
        if abs(remaining) < error:
            best, error = selected, abs(remaining)
    return best, error


def split_sources(rows: list[dict], seed: int) -> dict:
    """Assign whole sources in place, preferring connected speaker components near 95/5."""
    if len(rows) < 2 or len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Need at least two unique eligible sources and no duplicate IDs")
    ordered = sorted(rows, key=lambda r: r["source_id"])
    graph = nx.Graph()
    for row in ordered:
        pair = row["speakers"]
        graph.add_edge(pair["A"], pair["B"])
    components = list(nx.connected_components(graph))
    membership = {speaker: i for i, group in enumerate(components) for speaker in group}
    groups = defaultdict(list)
    for row in ordered:
        groups[membership[row["speakers"]["A"]]].append(row)

    total = sum(row["valid_samples"] for row in rows)
    target = HOLDOUT * total
    held, error = _holdout(list(groups.values()), target, seed)
    # Prefer disjoint speakers when neither policy can get within one percentage point.
    policy = "speaker_components"
    if error > 0.01 * total:
        candidate, source_error = _holdout([[row] for row in ordered], target, seed)
        if len(groups) == 1 or source_error <= 0.01 * total:
            held = candidate
            policy = "source"

    # Report source-level repetition separately from actual cross-split leakage.
    speakers = Counter()
    totals = {}
    sets = {}
    for row in rows:
        row["split"] = "validation" if row["source_id"] in held else "train"
        speakers.update(row["speakers"].values())
    for split in ("train", "validation"):
        subset = [row for row in rows if row["split"] == split]
        sets[split] = {s for row in subset for s in row["speakers"].values()}
        samples = sum(row["valid_samples"] for row in subset)
        totals[split] = dict(
            sources=len(subset),
            speakers=len(sets[split]),
            seconds=samples / SAMPLE_RATE,
            fraction=samples / total,
            distinct_summaries=len({row["summary_id"] for row in subset}),
        )
    return dict(
        **totals,
        policy=policy,
        components=len(groups),
        repeat_speakers=sum(count > 1 for count in speakers.values()),
        shared_speakers=len(sets["train"] & sets["validation"]),
    )


def prepare(
    data: Path, run_dir: Path, *, seed: int = 0, write_audio: bool = False, allow_speaker_overlap: bool = False
) -> dict:
    """Audit the delivery before writing any audio. Return aggregate counts without private text."""
    software = {name: version(name) for name in ("numpy", "syntok", "networkx", "soundfile", "soxr")}
    if f"syntok=={software['syntok']}" != SPLITTER:
        raise RuntimeError(f"Expected {SPLITTER}")
    delivery, groups, excluded = inventory(data)
    rate = delivery["sample_rate"]
    rows = _audit(data, groups, rate, excluded)
    report = split_sources(rows, seed)
    report["excluded"] = dict(Counter(item["reason"] for item in excluded))
    for field in ("words", "fillers", "punctuated_words", "sentences", "collisions", "placeholders", "frames"):
        report[field] = sum(row[field] for row in rows)

    # Bind the split and source timeline identities to the resolved run record.
    fields = ("archive_contents", "dataset_version", "transcript_schema_version", "sample_rate", "total_conversations")
    origin = {key: delivery[key] for key in fields}
    manifest = dict(schema=SCHEMA, delivery=origin, sources=rows, excluded=excluded)
    inputs = RunInputs(
        config=dict(schema=SCHEMA, sample_rate=SAMPLE_RATE, hop=HOP, holdout=HOLDOUT, resampler="soxr HQ"),
        seeds={"split": seed},
        data={"delivery": fingerprint(delivery), "manifest": fingerprint(manifest)},
        models={},
        precision="float32",
        software=software,
    )
    run_dir = check_run_directory(run_dir, inputs)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "manifest.json"
    if path.exists() and fingerprint(json.loads(path.read_bytes())) != inputs.data["manifest"]:
        raise ValueError("Stale Open Yap manifest")
    if not path.exists():
        temp = run_dir / "manifest.json.tmp"
        temp.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        temp.replace(path)
    if (run_dir / "run.json").exists() and not write_audio:
        return load_run(run_dir, inputs)["state"]["report"]
    state = dict(report=report, materialized=False)
    hardware = {"device": "cpu"}
    save_run(run_dir, inputs, hardware=hardware, state=state, history=[])
    if not write_audio:
        return report
    if report["shared_speakers"] and not allow_speaker_overlap:
        raise ValueError("Review speaker overlap in run.json before materializing with --allow-speaker-overlap")

    # Reload one source at a time after the split is settled. Complete mirrors are reusable.
    for row in rows:
        timeline = read_source(data, groups[row["source_id"]], rate)
        if fingerprint(timeline) != row["timeline_id"]:
            raise ValueError("Source changed since audit")
        materialize(data, timeline)
    state["materialized"] = True
    save_run(run_dir, inputs, hardware=hardware, state=state, history=[])
    return report


def main() -> None:
    """Print only aggregate diagnostics. Run with --materialize to write the processed mirror."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Directory under runs/ for the audit and split manifest")
    parser.add_argument("--data", type=Path, default=DATA, help="Parent of the extracted conversations directory")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--materialize", action="store_true", help="Write timelines and float mixtures under processed/"
    )
    parser.add_argument("--allow-speaker-overlap", action="store_true", help="Accept a reviewed source-only split")
    args = parser.parse_args()
    report = prepare(
        args.data,
        args.run_dir,
        seed=args.seed,
        write_audio=args.materialize,
        allow_speaker_overlap=args.allow_speaker_overlap,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
