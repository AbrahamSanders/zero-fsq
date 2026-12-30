"""Offline fixtures for AudioSet ontology, exclusions and exact decoded-duration sampling."""

from pathlib import Path

import pytest
import torch

from scripts import audioset
from scripts.audioset import DOMAINS, ROOTS, domain_map, read_audio, sample_clips
from scripts.records import recording_id


def test_domain_subtrees() -> None:
    """Retain descendants and omit multi-parent labels shared by two domains."""
    ontology = [{"id": root, "child_ids": [domain]} for domain, roots in ROOTS.items() for root in roots]
    ontology += [
        {"id": "speech", "child_ids": ["conversation"]},
        {"id": "conversation", "child_ids": []},
        {"id": "environmental", "child_ids": ["bell"]},
        {"id": "music", "child_ids": ["bell"]},
        {"id": "bell", "child_ids": []},
    ]
    mapping = domain_map(ontology)
    assert mapping["conversation"] == "speech"
    assert "bell" not in mapping
    for domain, roots in ROOTS.items():
        assert all(mapping[key] == domain for key in roots)


def test_quota_and_exclusions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Order is fixed by the input stream. A repeated video cannot fill a second quota."""

    def fixture(video_id: str, *labels: str) -> dict:
        """Supply a short decoded recording with repeated or mixed labels."""
        return {"video_id": video_id, "labels": list(labels)}

    def decode(row: dict) -> torch.Tensor | None:
        """Return valid, silent and invalid waveforms without audio dependencies."""
        match row["video_id"]:
            case "silent":
                return torch.ones(5)
            case "broken":
                return torch.tensor([0, torch.nan])
            case "unreadable":
                return None
        return torch.arange(4, dtype=torch.float32)

    monkeypatch.setattr(audioset, "decode_audio", decode)
    rows = [
        fixture("first", "speech", "speech"),
        fixture("first", "music"),
        fixture("mixed", "music", "environmental"),
        fixture("unknown", "speech", "other"),
        fixture("silent", "speech"),
        fixture("broken", "music"),
        fixture("unreadable", "environmental"),
        fixture("last", "speech"),
        fixture("full", "speech"),
        fixture("piano", "music"),
        fixture("gong", "music"),
        fixture("wind", "environmental"),
        fixture("rain", "environmental"),
    ]
    mapping = {domain: domain for domain in DOMAINS}
    one = sample_clips(rows, mapping, 7, tmp_path)
    two = sample_clips(rows, mapping, 7, tmp_path)
    assert one == two
    assert one["samples"] == dict.fromkeys(DOMAINS, 7)
    assert one["counts"] == dict.fromkeys(
        ["duplicate", "ambiguous", "unmapped", "silent", "invalid", "decode", "quota_filled"], 1
    )
    assert [item["samples"] for item in one["clips"]] == [4, 3] * 3
    assert one["clips"][0]["clip_id"] == recording_id("first", "mono")
    assert len({item["clip_id"] for item in one["clips"]}) == 6
    audio = read_audio(tmp_path, one["clips"][-1])
    assert audio.tolist() == [0, 1, 2]
    with pytest.raises(ValueError, match="Insufficient"):
        sample_clips(rows[:-1], mapping, 7, tmp_path)
    with pytest.raises(ValueError, match="One sample left"):
        sample_clips(rows, mapping, 5, tmp_path)


@pytest.mark.integration
def test_seeded_stream(monkeypatch: pytest.MonkeyPatch, run_dir: Path) -> None:
    """Use real Datasets shuffle on synthetic Parquet shards without fetching network data."""
    import datasets
    import pyarrow as pa
    import pyarrow.parquet as pq
    from torchcodec.encoders import AudioEncoder

    waveform = torch.linspace(-0.25, 0.25, 4410)
    encoder = AudioEncoder(waveform, sample_rate=44100)
    flac = encoder.to_tensor("flac")
    data = flac.numpy().tobytes()
    files = []
    for shard in "abc":
        path = run_dir / f"{shard}.parquet"
        rows = [
            {"video_id": f"{shard}-{i}", "labels": ["speech"], "audio": {"bytes": data, "path": "clip.flac"}}
            for i in range(4)
        ]
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, path)
        files.append(str(path))
    load_parquet = datasets.load_dataset

    def load(repo: str, subset: str, **kwargs):
        """Ensure sampling uses the pinned split and native cache."""
        assert (repo, subset, kwargs["split"]) == (audioset.REPO, "unbalanced", "train")
        assert kwargs["revision"] == audioset.REVISION and kwargs["streaming"] and "cache_dir" not in kwargs
        kwargs.pop("revision")
        return load_parquet("parquet", data_files=files, **kwargs)

    monkeypatch.setattr(datasets, "load_dataset", load)
    first = list(audioset.stream_rows(42, False))
    assert len(first) == 12
    decoded = audioset.decode_audio(first[0])
    assert decoded.shape == (2400,) and decoded.dtype == torch.float32
    assert audioset.decode_audio({"audio": {"bytes": b"corrupt", "path": None}}) is None
    assert first == list(audioset.stream_rows(42, False))
    assert first != list(audioset.stream_rows(43, False))
