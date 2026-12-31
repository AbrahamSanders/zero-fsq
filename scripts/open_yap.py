"""Read the extracted Open Yap full delivery and prepare one mixture per source."""

import json
import math
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import soxr

from scripts.codec import SAMPLE_RATE
from scripts.open_yap_timeline import align, alignment_stats, timed_words
from scripts.records import fingerprint

SCHEMA = 2
SPLITTER = "syntok==1.4.4"


def _read(path: Path) -> dict:
    """Read a JSON object without putting private text into diagnostics."""
    try:
        obj = json.loads(path.read_bytes())
    except FileNotFoundError as exc:
        raise ValueError(f"missing {path.name}") from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid {path.name}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"invalid {path.name}")
    return obj


def inventory(data: Path) -> tuple[dict, dict[str, dict], list[dict]]:
    """Read the delivery manifest and record exclusions before splitting whole conversations."""
    root = data / "conversations"
    if not (root / "manifest.json").is_file():
        raise ValueError(
            "Expected conversations/manifest.json from the full delivery. The Hub WebDataset sample differs."
        )
    manifest = _read(root / "manifest.json")
    if manifest.get("archive_contents") != "full" or manifest.get("audio_format") != "flac":
        raise ValueError("Expected the extracted full FLAC delivery")
    if (manifest.get("dataset_version"), manifest.get("transcript_schema_version")) != ("2.0", "1.1"):
        raise ValueError("Unsupported Open Yap delivery or transcript schema")
    ids = manifest["conversation_ids"]
    if not ids or len(set(ids)) != len(ids) or len(ids) != manifest["total_conversations"]:
        raise ValueError("Inconsistent conversation inventory")
    if set(ids) != {p.name for p in root.iterdir() if p.is_dir()}:
        raise ValueError("Conversation directories differ from manifest")

    sources = {}
    excluded = []
    for name in sorted(ids):
        try:
            meta = _read(root / name / "meta.json")
            if meta.get("conversation_id") != name:
                raise ValueError("conversation ID mismatch")
            if meta.get("is_segment") is True:
                warnings.warn(f"Skipping {name} because is_segment=true", stacklevel=2)
                excluded.append(dict(source_id=name, reason="segmented conversation"))
                continue
            if meta.get("is_segment") is not False or meta.get("source_conversation_id"):
                raise ValueError("inconsistent source ID")
            sources[name] = meta
        except ValueError as exc:
            excluded.append(dict(source_id=name, reason=str(exc)))
    return manifest, sources, excluded


def _matches_duration(seconds: float, rate: int, samples: int) -> bool:
    """Allow metadata rounding within one sample. Paired audio lengths must match exactly."""
    return math.isclose(seconds * rate, samples, rel_tol=0, abs_tol=1)


def _track(folder: Path, label: str, speaker_id: str, rate: int) -> dict:
    """Cross-check the isolated mono FLAC header and the speaker recording metadata."""
    stem = f"speaker_{label.lower()}"
    path = folder / f"{stem}.flac"
    meta = _read(folder / f"{stem}_meta.json")
    if meta["speaker_id"] != speaker_id:
        raise ValueError("speaker ID mismatch")
    info = sf.info(path)
    recording = meta["recording"]
    if info.format != "FLAC" or info.channels != 1 or recording["channels"] != 1:
        raise ValueError("expected mono FLAC")
    if info.samplerate != rate or recording["sample_rate"] != rate:
        raise ValueError("sample rate mismatch")
    if not info.frames or not _matches_duration(recording["duration_seconds"], rate, info.frames):
        raise ValueError("recording duration mismatch")
    stat = path.stat()
    return dict(
        path=f"conversations/{folder.name}/{path.name}",
        samples=info.frames,
        bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )


def read_words(data: Path, timeline: dict, speaker: str) -> list[dict]:
    """Recover a speaker's chronological word list for diagnostics or enrollment selection.

    Slice by [start_word, stop_word) from a sentence. Each word's index addresses
    the original transcript even if its records arrived out of order.
    """
    track = timeline["tracks"][speaker]
    folder = data / "conversations" / timeline["source_id"]
    transcript = _read(folder / f"speaker_{speaker.lower()}_transcript.json")
    if transcript["conversation_id"] != folder.name or transcript["speaker_index"] != speaker.lower():
        raise ValueError("transcript identity mismatch")
    duration = track["samples"] / timeline["source_rate"]
    return timed_words(transcript, duration)


def read_source(data: Path, meta: dict, rate: int) -> tuple[dict, dict]:
    """Build one sentence timeline and its separate audit statistics from metadata and FLAC headers."""
    for field in ("speaker_a_id", "speaker_b_id", "conversation_summary"):
        if not isinstance(meta.get(field), str) or not meta[field].strip():
            raise ValueError(f"missing {field}")
    if meta["speaker_a_id"] == meta["speaker_b_id"]:
        raise ValueError("identical speakers")

    # Assume synchronized recordings and require equal sample rates and counts.
    name = meta["conversation_id"]
    folder = data / "conversations" / name
    speakers = {"A": meta["speaker_a_id"], "B": meta["speaker_b_id"]}
    tracks = {label: _track(folder, label, speaker, rate) for label, speaker in speakers.items()}
    samples = tracks["A"]["samples"]
    if tracks["B"]["samples"] != samples or not _matches_duration(meta["duration_seconds"], rate, samples):
        raise ValueError("track length mismatch")

    timeline = dict(
        schema=SCHEMA,
        splitter=SPLITTER,
        source_id=name,
        speakers=speakers,
        conversation_summary=meta["conversation_summary"],
        source_rate=rate,
        tracks=tracks,
        mixture="mixture.wav",
    )
    words = {label: read_words(data, timeline, label) for label in speakers}
    # libsoxr rounds the complete output length to the nearest sample, ties forward.
    valid_samples = (2 * samples * SAMPLE_RATE + rate) // (2 * rate)
    alignment = align(words, valid_samples)
    timeline.update(alignment)
    stats = alignment_stats(words, timeline)
    stats["words_id"] = fingerprint(words)
    return timeline, stats


def _mix(data: Path, timeline: dict, path: Path) -> None:
    """Average paired float32 samples and resample continuously, flushing only at source end."""
    rate = timeline["source_rate"]
    stream = soxr.ResampleStream(rate, SAMPLE_RATE, 1, quality="HQ")
    a, b = timeline["tracks"]["A"], timeline["tracks"]["B"]
    with (
        sf.SoundFile(data / a["path"]) as left,
        sf.SoundFile(data / b["path"]) as right,
        sf.SoundFile(path, "w", SAMPLE_RATE, 1, subtype="FLOAT") as output,
    ):
        remaining = a["samples"]
        while remaining:
            count = min(remaining, rate * 10)
            x = left.read(count, dtype="float32")
            y = right.read(count, dtype="float32")
            if len(x) != count or len(y) != count:
                raise ValueError("short FLAC read")
            remaining -= count
            mixture = (x + y) * 0.5
            chunk = stream.resample_chunk(mixture, last=remaining == 0)
            if not np.isfinite(chunk).all():
                raise ValueError("nonfinite mixture")
            output.write(chunk)
        if output.tell() != timeline["valid_samples"]:
            raise ValueError("resampled length mismatch")


def materialize(data: Path, timeline: dict) -> Path:
    """Publish one complete source in the processed mirror and refuse stale outputs."""
    mirror = data / "processed"
    name = timeline["source_id"]
    target = mirror / name
    if mirror.is_symlink() or target.is_symlink() or target.parent != mirror or name in (".", ".."):
        raise ValueError("unsafe processed path")
    if target.exists():
        saved = _read(target / "timeline.json")
        info = sf.info(target / "mixture.wav")
        if (
            fingerprint(saved) != fingerprint(timeline)
            or info.frames != timeline["valid_samples"]
            or info.samplerate != SAMPLE_RATE
            or info.channels != 1
            or info.subtype != "FLOAT"
        ):
            raise ValueError("stale processed source")
        return target

    # Rename both files together so an interrupted mix cannot look complete.
    mirror.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=mirror) as temporary:
        folder = Path(temporary)
        _mix(data, timeline, folder / "mixture.wav")
        payload = json.dumps(timeline, ensure_ascii=False, allow_nan=False)
        (folder / "timeline.json").write_text(payload + "\n", encoding="utf-8")
        folder.rename(target)
    return target
