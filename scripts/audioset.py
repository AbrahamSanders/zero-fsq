"""Stream pinned AudioSet rows and freeze disjoint, duration-matched 24 kHz references."""

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch

from scripts.codec import SAMPLE_RATE
from scripts.records import recording_id

REPO = "agkphysics/AudioSet"
REVISION = "0c609e8302cf139307f639c57652032af0a88041"
BUFFER = 128
ROOTS = {
    "speech": ["/m/09x0r"],
    "music": ["/m/04rlf"],
    "environmental": ["/m/0jbk", "/m/059j3w", "/t/dd00041"],
}
DOMAINS = tuple(ROOTS)


def domain_map(ontology: list[dict]) -> dict[str, str]:
    """Expand the v1 subtree roots, removing IDs reachable from more than one domain."""
    children = {item["id"]: item["child_ids"] for item in ontology}
    assignments = {}
    for domain, roots in ROOTS.items():
        pending = roots.copy()
        seen = set()
        while pending:
            label = pending.pop()
            if label not in seen:
                seen.add(label)
                pending.extend(children[label])
                assignments.setdefault(label, set()).add(domain)
    return {label: next(iter(domains)) for label, domains in assignments.items() if len(domains) == 1}


def load_domains() -> dict[str, str]:
    """Use the same Hub revision for the ontology and the unbalanced training split."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, "ontology.json", revision=REVISION, repo_type="dataset", token=False)
    ontology = json.loads(Path(path).read_text())
    return domain_map(ontology)


def stream_rows(seed: int, event_pilot: bool) -> Iterator[dict]:
    """Shuffle shards and a bounded buffer before decoding. Keep the default HF cache."""
    from datasets import Audio, Dataset, Features, List, Value, load_dataset
    from pyarrow.dataset import ParquetFragmentScanOptions

    # Defer decoding until after label and quota checks.
    features = Features({"video_id": Value("string"), "labels": List(Value("string"))})
    if not event_pilot:
        features["audio"] = Audio(decode=False)
    rows = load_dataset(
        REPO,
        "unbalanced",
        split="train",
        revision=REVISION,
        token=False,
        streaming=True,
        columns=list(features),
        features=features,
        fragment_scan_options=ParquetFragmentScanOptions(pre_buffer=False),
    )
    if not event_pilot:
        yield from rows.shuffle(seed=seed, buffer_size=BUFFER)
        return

    # A small ingestion check can request individual FLACs without reading mixed audio shards.
    # Drain the first metadata shard so Arrow has no pending I/O on interpreter exit.
    shard = rows.shard(num_shards=rows.num_shards, index=0)
    candidates = [dict(row, offset=i) for i, row in enumerate(shard) if i < 800]
    dataset = Dataset.from_list(candidates)
    yield from dataset.shuffle(seed=seed)


def _event_audio(row: dict) -> dict:
    """Fetch one selected event through Datasets, rejecting a changed viewer snapshot."""
    from datasets import DownloadManager

    url = (
        f"https://datasets-server.huggingface.co/rows?dataset={REPO}&config=unbalanced"
        f"&split=train&offset={row['offset']}&length=1"
    )
    with urlopen(url, timeout=60) as response:
        if response.headers["x-revision"] != REVISION:
            raise ValueError("AudioSet viewer revision changed")
        item = json.load(response)["rows"][0]["row"]
    if item["video_id"] != row["video_id"] or item["labels"] != row["labels"]:
        raise ValueError("AudioSet row mismatch")
    url = next(audio["src"] for audio in item["audio"] if audio["type"] == "audio/flac")
    path = DownloadManager().download(url)
    return {"path": path, "bytes": None}


def decode_audio(row: dict) -> torch.Tensor | None:
    """Return mono 24 kHz FP32 samples or None on a corrupt FLAC. Propagate transport errors."""
    from datasets import Audio

    data = _event_audio(row) if "offset" in row else row["audio"]
    if not data or not (data.get("bytes") or data.get("path")):
        return None
    feature = Audio(sampling_rate=SAMPLE_RATE)
    try:
        decoder = feature.decode_example(data)
        samples = decoder.get_all_samples()
    except RuntimeError as exc:
        if "Invalid data found" in str(exc):
            return None
        raise
    if samples.sample_rate != SAMPLE_RATE:
        raise ValueError("Unexpected TorchCodec sample rate")
    # Preserve the arithmetic channel mean even when FFmpeg's default mix applies gain.
    return samples.data.mean(dim=0)


def _classify(row: dict, mapping: dict[str, str], seen: set[str]) -> str:
    """Return the unique domain or the first exclusion reason, before fetching audio."""
    video_id = row["video_id"]
    if not video_id:
        return "missing_id"
    if video_id in seen:
        return "duplicate"
    seen.add(video_id)
    labels = set(row["labels"] or [])
    if not labels or not labels.issubset(mapping):
        return "unmapped"
    domains = {mapping[key] for key in labels}
    if len(domains) != 1:
        return "ambiguous"
    domain = domains.pop()
    # In the small event pilot, use only isolated wood block or gong events for Music.
    if "offset" in row and domain == "music" and not labels <= {"/m/01sm1g", "/m/0mbct"}:
        return "outside_pilot"
    return domain


def sample_clips(rows: Iterable[dict], mapping: dict[str, str], quota: int, directory: Path) -> dict:
    """Keep the first quota valid samples per domain. Fail if the stream runs out."""
    if quota < 2:
        raise ValueError("Expected at least two samples per domain")
    directory.mkdir(parents=True, exist_ok=True)
    clips, excluded, seen = [], [], set()
    totals = dict.fromkeys(DOMAINS, 0)
    for position, row in enumerate(rows):
        domain = _classify(row, mapping, seen)
        clip_id = recording_id(row["video_id"] or f"missing-{position}", "mono")
        source = {"position": position, "clip_id": clip_id, "labels": row["labels"]}
        if domain in totals and totals[domain] == quota:
            domain = "quota_filled"
        if domain not in totals:
            excluded.append(dict(source, reason=domain))
            continue

        # Preserve the original reference up to the one allowed end-of-quota cut.
        decoded = decode_audio(row)
        if decoded is None:
            excluded.append(dict(source, reason="decode"))
            continue
        remaining = quota - totals[domain]
        if remaining == 1:
            raise ValueError(f"One sample left in {domain} cannot form a nonconstant SI-SDR reference")
        audio = decoded[:remaining]
        if audio.numel() < 2 or not torch.isfinite(audio).all():
            excluded.append(dict(source, reason="invalid"))
            continue
        if audio.min() == audio.max():
            excluded.append(dict(source, reason="silent"))
            continue
        samples = audio.numpy()
        np.save(directory / f"{clip_id}.npy", samples)
        clips.append(
            dict(
                source,
                domain=domain,
                decoded_samples=len(decoded),
                samples=len(audio),
                sha256=hashlib.sha256(samples).hexdigest(),
            )
        )
        totals[domain] += len(audio)
        if min(totals.values()) == quota:
            break
    if min(totals.values()) != quota:
        raise ValueError(f"Insufficient valid audio for {quota} samples per domain: {totals}")
    counts = Counter(item["reason"] for item in excluded)
    return {
        "sample_rate": SAMPLE_RATE,
        "samples": totals,
        "clips": clips,
        "exclusions": excluded,
        "counts": dict(counts),
    }


def read_audio(directory: Path, clip: dict) -> torch.Tensor:
    """Verify the unnormalized reference before using it for encoding or scoring."""
    samples = np.load(directory / f"{clip['clip_id']}.npy")
    if samples.shape != (clip["samples"],) or hashlib.sha256(samples).hexdigest() != clip["sha256"]:
        raise ValueError("Stale or damaged reference")
    return torch.from_numpy(samples)
