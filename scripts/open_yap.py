"""Read the extracted Open Yap full delivery and prepare one mixture per source."""

import json
import math
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import soxr

from scripts.codec import SAMPLE_RATE
from scripts.open_yap_timeline import align, timed_words
from scripts.records import fingerprint

SCHEMA = 1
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


def inventory(data: Path) -> tuple[dict, dict[str, list[dict]], list[dict]]:
    """Group folders by source before assessing eligibility, including multi-part deliveries."""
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

    groups = defaultdict(list)
    excluded = []
    for name in sorted(ids):
        try:
            meta = _read(root / name / "meta.json")
            if meta.get("conversation_id") != name:
                raise ValueError("conversation ID mismatch")
            source = meta.get("source_conversation_id")
            if bool(source) != meta.get("is_segment") or (source and not isinstance(source, str)):
                raise ValueError("inconsistent source ID")
            groups[source or name].append(meta)
        except ValueError as exc:
            excluded.append(dict(conversations=[name], reason=str(exc)))
    return manifest, dict(groups), excluded


def _check_parts(parts: list[dict]) -> None:
    """Require a complete, ordered source with one unchanged speaker mapping and summary."""
    if parts[0]["is_segment"] or len(parts) > 1:
        indices = [p["segment_index"] for p in parts]
        if indices not in (list(range(len(parts))), list(range(1, len(parts) + 1))):
            raise ValueError("incomplete or duplicate source segments")
        if any(p["segment_count"] != len(parts) for p in parts):
            raise ValueError("incomplete source segments")
    for part in parts:
        for field in ("speaker_a_id", "speaker_b_id", "conversation_summary"):
            if not isinstance(part.get(field), str) or not part[field].strip():
                raise ValueError(f"missing {field}")
            if part[field] != parts[0][field]:
                raise ValueError(f"inconsistent {field}")
        if part["speaker_a_id"] == part["speaker_b_id"]:
            raise ValueError("identical speakers")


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


def read_source(data: Path, parts: list[dict], rate: int) -> dict:
    """Build a versioned timeline from metadata and headers only. Reject unreliable sources."""
    parts = sorted(parts, key=lambda p: p.get("segment_index") or 0)
    _check_parts(parts)
    first = parts[0]
    speakers = {"A": first["speaker_a_id"], "B": first["speaker_b_id"]}
    words = {"A": [], "B": []}
    tracks = []
    samples = 0

    # Join adjacent parts on the original sample clock, prior to resampling or snapping.
    for part in parts:
        name = part["conversation_id"]
        folder = data / "conversations" / name
        pair = {label: _track(folder, label, speaker, rate) for label, speaker in speakers.items()}
        length = pair["A"]["samples"]
        if pair["B"]["samples"] != length or not _matches_duration(part["duration_seconds"], rate, length):
            raise ValueError("track length mismatch")
        if part["is_segment"]:
            start, end = part["segment_start_seconds"], part["segment_end_seconds"]
            if round(start * rate) != samples or round(end * rate) != samples + length:
                raise ValueError("gap or overlap between source segments")

        for label, track in pair.items():
            transcript = _read(folder / f"speaker_{label.lower()}_transcript.json")
            if transcript["conversation_id"] != name or transcript["speaker_index"] != label.lower():
                raise ValueError("transcript identity mismatch")
            items = timed_words(transcript, samples / rate, length / rate)
            track.update(start_word=len(words[label]), stop_word=len(words[label]) + len(items))
            words[label].extend(items)
        tracks.append(dict(conversation_id=name, start_sample=samples, tracks=pair))
        samples += length

    # libsoxr rounds the complete output length to the nearest sample, ties forward.
    valid_samples = (2 * samples * SAMPLE_RATE + rate) // (2 * rate)
    timeline = align(words, valid_samples)
    timeline.update(
        schema=SCHEMA,
        splitter=SPLITTER,
        source_id=first.get("source_conversation_id") or first["conversation_id"],
        speakers=speakers,
        conversation_summary=first["conversation_summary"],
        source_rate=rate,
        parts=tracks,
        words=words,
        mixture="mixture.wav",
    )
    return timeline


def _mix(data: Path, timeline: dict, path: Path) -> None:
    """Average paired float32 samples and resample continuously, flushing only at source end."""
    rate = timeline["source_rate"]
    stream = soxr.ResampleStream(rate, SAMPLE_RATE, 1, quality="HQ")
    parts = timeline["parts"]
    with sf.SoundFile(path, "w", SAMPLE_RATE, 1, subtype="FLOAT") as output:
        for i, part in enumerate(parts):
            a, b = (part["tracks"][label] for label in ("A", "B"))
            with sf.SoundFile(data / a["path"]) as left, sf.SoundFile(data / b["path"]) as right:
                remaining = a["samples"]
                while remaining:
                    count = min(remaining, rate * 10)
                    x = left.read(count, dtype="float32")
                    y = right.read(count, dtype="float32")
                    if len(x) != count or len(y) != count:
                        raise ValueError("short FLAC read")
                    remaining -= count
                    mixture = (x + y) * 0.5
                    final = i == len(parts) - 1 and remaining == 0
                    chunk = stream.resample_chunk(mixture, last=final)
                    if not np.isfinite(chunk).all():
                        raise ValueError("nonfinite mixture")
                    output.write(chunk)
        if output.tell() != timeline["valid_samples"]:
            raise ValueError("resampled length mismatch")


def materialize(data: Path, timeline: dict) -> Path:
    """Publish one complete source in the processed mirror and refuse stale outputs."""
    mirror = data / "processed"
    name = timeline["parts"][0]["conversation_id"]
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
