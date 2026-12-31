"""Exercise S04 on small local deliveries, without a model or real speakers."""

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import soxr

from scripts.codec import HOP, SAMPLE_RATE
from scripts.open_yap import inventory, materialize, read_source, read_words
from scripts.open_yap_timeline import sentence_groups
from scripts.prepare_open_yap import prepare, split_sources
from scripts.records import fingerprint

RATE = 48000


def _save(path: Path, **fields) -> None:
    """Write a fixture JSON object, optionally updating individual fields."""
    obj = json.loads(path.read_bytes()) if path.exists() else {}
    path.write_text(json.dumps(obj | fields))


def _conversation(data: Path, name: str, speakers: str, length: int = 16000) -> Path:
    """Add one short, two-track FLAC pair with the full delivery's file layout."""
    root = data / "conversations"
    folder = root / name
    folder.mkdir(parents=True)
    ids = sorted(p.name for p in root.iterdir() if p.is_dir())
    _save(
        root / "manifest.json",
        archive_contents="full",
        dataset_version="2.0",
        transcript_schema_version="1.1",
        audio_format="flac",
        sample_rate=RATE,
        total_conversations=len(ids),
        conversation_ids=ids,
    )
    duration = length / RATE
    _save(
        folder / "meta.json",
        conversation_id=name,
        speaker_a_id=speakers[0],
        speaker_b_id=speakers[1],
        duration_seconds=duration,
        conversation_summary="  A supplied summary. ",
        is_segment=False,
    )
    for label, speaker, level in zip("ab", speakers, (0.75, -0.25), strict=True):
        stem = f"speaker_{label}"
        samples = np.full(length, level, dtype=np.float32)
        samples[-100:] = 0
        sf.write(folder / f"{stem}.flac", samples, RATE)
        _save(
            folder / f"{stem}_meta.json",
            speaker_id=speaker,
            recording=dict(sample_rate=RATE, channels=1, duration_seconds=duration),
        )
        _save(
            folder / f"{stem}_transcript.json",
            conversation_id=name,
            speaker_index=label,
            text="Um, yes.",
            words=[
                dict(word="Um,", type="filler", start=0.02, end=0.05),
                dict(word="yes.", type="word", start=0.1, end=0.15),
            ],
        )
    return folder


def test_full_delivery(tmp_path: Path, run_dir: Path) -> None:
    """Audit without audio, then round-trip an unpadded mixture and its mapped words."""
    _conversation(tmp_path, "one", "xy", RATE * 10 + 6401)
    _conversation(tmp_path, "two", "zw")
    source = tmp_path / "conversations"
    original = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    report = prepare(tmp_path, run_dir)
    assert not (tmp_path / "processed").exists()
    assert report["shared_speakers"] == 0
    assert report["validation"]["distinct_summaries"] == 1
    assert report["fillers"] == report["punctuated_words"] == 4
    assert report["collisions"] == 2
    assert report["starts_per_frame"] == {"2": 2}
    assert prepare(tmp_path, run_dir, write_audio=True) == report
    run = json.loads((run_dir / "run.json").read_bytes())
    manifest = json.loads((run_dir / "manifest.json").read_bytes())
    assert run["state"]["materialized"]
    assert run["inputs"]["data"]["manifest"] == fingerprint(manifest)
    assert {r["split"] for r in manifest["sources"]} == {"train", "validation"}
    row = manifest["sources"][0]
    timeline_path = tmp_path / row["timeline"]
    assert timeline_path == tmp_path / "processed/one/timeline.json"
    timeline = json.loads(timeline_path.read_bytes())
    assert fingerprint(timeline) == row["timeline_id"]
    assert timeline["schema"] == 2
    assert timeline["conversation_summary"] == "  A supplied summary. "
    assert "words" not in timeline
    assert "parts" not in timeline
    assert read_words(tmp_path, timeline, "A")[0]["type"] == "filler"
    assert read_words(tmp_path, timeline, "B")[1]["end"] == 0.15
    tracks = timeline["tracks"]
    assert tracks["A"]["path"] == "conversations/one/speaker_a.flac"
    assert tracks["B"]["path"] == "conversations/one/speaker_b.flac"
    wave, rate = sf.read(timeline_path.parent / timeline["mixture"], dtype="float32")
    assert wave.ndim == 1 and rate == SAMPLE_RATE
    assert len(wave) == timeline["valid_samples"] == 243201
    assert timeline["padding_samples"] == HOP - 1
    assert timeline["num_frames"] == 77
    signal = np.full(RATE * 10 + 6401, 0.25, dtype=np.float32)
    signal[-100:] = 0
    expected = soxr.resample(signal, RATE, SAMPLE_RATE, quality="HQ")
    np.testing.assert_allclose(wave, expected, atol=1e-6)
    np.testing.assert_allclose(wave[100:-150], 0.25, atol=1e-5)
    assert original == {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    assert prepare(tmp_path, run_dir, write_audio=True) == report
    assert prepare(tmp_path, run_dir) == report
    assert json.loads((run_dir / "run.json").read_bytes()) == run
    with pytest.raises(ValueError, match="Stale"):
        prepare(tmp_path, run_dir, seed=1)
    _save(timeline_path, valid_samples=1)
    with pytest.raises(ValueError, match="stale processed"):
        prepare(tmp_path, run_dir, write_audio=True)


def test_skip_segmented_conversation(tmp_path: Path, run_dir: Path) -> None:
    """A segmented source triggers a warning and never enters either split or the mirror."""
    _conversation(tmp_path, "first", "xy")
    _conversation(tmp_path, "other", "uv")
    folder = _conversation(tmp_path, "partial", "pq")
    _save(folder / "meta.json", is_segment=True)
    with pytest.warns(UserWarning, match="is_segment=true"):
        report = prepare(tmp_path, run_dir, write_audio=True)
    assert report["excluded"] == {"segmented conversation": 1}
    manifest = json.loads((run_dir / "manifest.json").read_bytes())
    assert {r["source_id"] for r in manifest["sources"]} == {"first", "other"}
    assert not (tmp_path / "processed/partial").exists()


def test_reload_word_timings(tmp_path: Path, run_dir: Path) -> None:
    """Map sorted word ranges back to input indices and detect edits outside sentence onsets."""
    folder = _conversation(tmp_path, "one", "xy")
    _conversation(tmp_path, "two", "zw")
    transcript = folder / "speaker_a_transcript.json"
    items = json.loads(transcript.read_bytes())["words"][::-1]
    _save(transcript, words=items)
    prepare(tmp_path, run_dir, write_audio=True)
    timeline = json.loads((tmp_path / "processed/one/timeline.json").read_bytes())
    first = timeline["sentences"][0]
    words = read_words(tmp_path, timeline, first["speaker"])
    indices = [w["index"] for w in words[first["start_word"] : first["stop_word"]]]
    assert indices == [1, 0]
    assert " ".join(items[i]["word"] for i in indices) == first["text"]
    items[0]["end"] += 0.01
    _save(transcript, words=items)
    with pytest.raises(ValueError, match="Stale"):
        prepare(tmp_path, run_dir)


def test_documented_timeline(tmp_path: Path) -> None:
    """Check that B's earlier onset puts B first even though both sentences start at frame 8."""
    folder = _conversation(tmp_path, "example", "xy", 156000)
    _save(folder / "meta.json", conversation_summary="Two friends agree on a change of plans.")
    turns = {
        "a": [("Uh-huh.", 1.03, 1.493), ("No.", 2.01, 2.436), ("No.", 2.06, 2.493)],
        "b": [("Yeah.", 1.01, 1.562), ("Okay.", 2.8, 3.1)],
    }
    for speaker, entries in turns.items():
        words = [dict(word=text, start=start, end=end, type="word") for text, start, end in entries]
        text = " ".join(w["word"] for w in words)
        _save(folder / f"speaker_{speaker}_transcript.json", words=words, text=text)
    _, sources, _ = inventory(tmp_path)
    timeline, stats = read_source(tmp_path, sources["example"], RATE)
    path = Path(__file__).resolve().parents[2] / "docs/examples/open_yap/timeline.json"
    example = json.loads(path.read_bytes())
    # FLAC size and file timestamps depend on the local encoder and filesystem.
    for speaker, track in timeline["tracks"].items():
        for field in ("mtime_ns", "bytes"):
            track[field] = example["tracks"][speaker][field]
    assert timeline == example
    assert stats["starts_per_frame"] == {"2": 2, "1": 1}
    groups = list(sentence_groups(example))
    assert [(start, stop) for start, stop, _ in groups] == [(8, 15), (15, 21), (21, 25)]
    assert [" ".join(f"{s['speaker']}: {s['text']}" for s in group) for _, _, group in groups] == [
        "B: Yeah. A: Uh-huh.",
        "A: No. A: No.",
        "B: Okay.",
    ]


def test_exclusions(tmp_path: Path, run_dir: Path) -> None:
    """Keep unrelated sources and flag missing inputs, rate errors and unreliable words."""
    _conversation(tmp_path, "good", "xy")
    _conversation(tmp_path, "other", "zw")
    for case in ("summary", "onset", "rate", "length", "text", "identity", "track"):
        folder = _conversation(tmp_path, case, "pq")
        transcript = folder / "speaker_b_transcript.json"
        match case:
            case "summary":
                _save(folder / "meta.json", conversation_summary="")
            case "onset":
                _save(transcript, words=[dict(word="Um,", type="filler", end=0.1)])
            case "rate":
                sf.write(folder / "speaker_b.flac", np.zeros(16000), 44100)
            case "length":
                sf.write(folder / "speaker_b.flac", np.zeros(15999), RATE)
            case "text":
                _save(transcript, text="Completely different.")
            case "identity":
                _save(transcript, speaker_index="a")
            case "track":
                (folder / "speaker_b.flac").unlink()
    report = prepare(tmp_path, run_dir)
    assert report["excluded"] == {
        "missing conversation_summary": 1,
        "missing word onset": 1,
        "sample rate mismatch": 1,
        "track length mismatch": 1,
        "transcript and timed words disagree": 1,
        "transcript identity mismatch": 1,
        "unreadable track": 1,
    }


def test_speaker_components() -> None:
    """Transitive pairs stay together and input order does not change a seeded 95/5 split."""
    rows = [
        dict(source_id=str(i), speakers={"A": str(i), "B": str(i + 1)}, valid_samples=24000, summary_id=str(i))
        for i in range(18)
    ]
    for i in ("x", "y"):
        rows.append(dict(source_id=i, speakers={"A": i, "B": i * 2}, valid_samples=24000, summary_id=i))
    report = split_sources(rows, 7)
    assert report["repeat_speakers"] == 17
    assert report["shared_speakers"] == 0
    assert report["validation"]["fraction"] == 0.05
    assert report["train"]["sources"] == 19
    assert {r["split"] for r in rows[:18]} == {"train"}
    reverse = [row.copy() for row in reversed(rows)]
    assert split_sources(reverse, 7) == report
    assert reverse == rows[::-1]
    with pytest.raises(ValueError, match="duplicate"):
        split_sources(rows + rows[:1], 7)


def test_connected_delivery_requires_review(tmp_path: Path, run_dir: Path) -> None:
    """Propose a source-disjoint fallback and wait for acceptance before writing mixtures."""
    _conversation(tmp_path, "first", "xy")
    _conversation(tmp_path, "other", "yz")
    with pytest.raises(ValueError, match="--allow-shared-speakers-across-splits"):
        prepare(tmp_path, run_dir, write_audio=True)
    run = json.loads((run_dir / "run.json").read_bytes())
    assert run["state"]["report"]["shared_speakers"] == 1
    assert not (tmp_path / "processed").exists()
    prepare(tmp_path, run_dir, write_audio=True, allow_shared_speakers_across_splits=True)
    assert (tmp_path / "processed/first/mixture.wav").is_file()


def test_dominant_component() -> None:
    """If a single group takes 99%, disclose overlap in the proposed 5% source holdout."""
    rows = [
        dict(source_id=str(i), speakers={"A": "a", "B": "b"}, valid_samples=1, summary_id=str(i)) for i in range(100)
    ]
    rows[0]["speakers"] = {"A": "c", "B": "d"}
    report = split_sources(rows, 0)
    assert report["policy"] == "source"
    assert report["shared_speakers"] == 2
    assert report["validation"]["fraction"] == 0.05


def test_delivery_and_mirror_guards(tmp_path: Path) -> None:
    """Do not treat tar archives as the full delivery or follow mirror links into the originals."""
    (tmp_path / "sample.tar").touch()
    with pytest.raises(ValueError, match="WebDataset"):
        inventory(tmp_path)
    folder = _conversation(tmp_path, "one", "xy")
    _, sources, _ = inventory(tmp_path)
    timeline, _ = read_source(tmp_path, sources["one"], RATE)
    (tmp_path / "processed").symlink_to(folder.parent, target_is_directory=True)
    with pytest.raises(ValueError, match="unsafe"):
        materialize(tmp_path, timeline)
    assert not (folder / "timeline.json").exists()
