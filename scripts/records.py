"""Deterministic input identities and resumable JSON records for experiment scripts."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scripts import RUNS_DIR
from scripts.stack import Checkpoint

_SCHEMA = 1


def fingerprint(value: object) -> str:
    """Hash JSON data with stable object ordering, preserving list order and rejecting NaNs."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def recording_id(source_id: str, stream: str) -> str:
    """Identify an independent recording, reusing the ID across all chunks of that stream."""
    if not source_id or not stream:
        raise ValueError("Both source ID and stream are required")
    return fingerprint({"source": source_id, "stream": stream})


@dataclass(frozen=True)
class RunInputs:
    """Resolved JSON settings and input fingerprints shared by a run and its caches."""

    config: dict[str, Any]
    seeds: dict[str, int]
    data: dict[str, str]
    models: dict[str, Checkpoint]
    precision: str
    software: dict[str, str]

    @property
    def cache_key(self) -> str:
        """Exclude output location, hardware and mutable progress from cache identity."""
        inputs = asdict(self)
        return fingerprint({"schema": _SCHEMA, "inputs": inputs})


def load_run(output_dir: Path, inputs: RunInputs) -> dict[str, Any]:
    """Read run.json before reuse. Raise ValueError for stale inputs or damaged metadata."""
    path = output_dir / "run.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema", "inputs", "cache_key", "output_dir", "hardware", "state", "history"}
    if not isinstance(record, dict) or not required.issubset(record):
        raise ValueError(f"Incomplete run record: {path}")
    stored_key = fingerprint({"schema": record["schema"], "inputs": record["inputs"]})
    if stored_key != record["cache_key"] or stored_key != inputs.cache_key:
        raise ValueError(f"Stale or inconsistent run record: {path}")
    return record


def check_run_directory(output_dir: Path, inputs: RunInputs) -> Path:
    """Validate the destination before writing a run record or any related artifacts."""
    output_dir = output_dir.resolve()
    if not output_dir.is_relative_to(RUNS_DIR):
        raise ValueError(f"Choose an output directory under {RUNS_DIR}")
    if (output_dir / "run.json").exists():
        load_run(output_dir, inputs)
    return output_dir


def save_run(
    output_dir: Path,
    inputs: RunInputs,
    *,
    hardware: dict[str, Any],
    state: dict[str, Any],
    history: list[dict[str, Any]],
) -> Path:
    """Atomically save progress under runs/, refusing to overwrite a different run.

    Use one writer per directory. Pass a checkpoint reference and cursor as state. Trainer runs can pass
    TrainerState.log_history directly and leave optimizer and RNG data in the checkpoint.
    """
    output_dir = check_run_directory(output_dir, inputs)
    path = output_dir / "run.json"

    # Serialize before touching the previous checkpoint record.
    record = {
        "schema": _SCHEMA,
        "cache_key": inputs.cache_key,
        "inputs": asdict(inputs),
        "output_dir": str(output_dir),
        "hardware": hardware,
        "state": state,
        "history": history,
    }
    payload = json.dumps(record, allow_nan=False, sort_keys=True, indent=2)
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(payload + "\n", encoding="utf-8")
    temporary.replace(path)
    return path
