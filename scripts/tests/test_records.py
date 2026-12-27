"""Offline checks for stream identity, progress restoration and cache invalidation."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from scripts import RUNS_DIR
from scripts.records import RunInputs, load_run, recording_id, save_run
from scripts.stack import CODEC, QWEN


@pytest.fixture
def inputs() -> RunInputs:
    """Describe one synthetic recording with a fixed preparation recipe."""
    return RunInputs(
        config={"audio": {"sample_rate": 24000, "hop": 3200}},
        seeds={"probe": 17},
        data={"fixture": "dataset-fingerprint"},
        models={"codec": CODEC},
        precision="float32",
        software={"torch": "2.16.0"},
    )


def test_recording_id() -> None:
    """Chunk boundaries leave IDs unchanged, independent streams receive distinct IDs."""
    mixture = recording_id("fixture-1", "mix")
    assert mixture == "ca4502319b7f45494f58ab1c537d0b85b4c0e825e03a11d6c0d7b3d6bea31694"
    assert recording_id("fixture-1", "mix") == mixture
    assert recording_id("fixture-2", "mix") != mixture
    assert recording_id("fixture-1", "enrollment-A") != mixture
    with pytest.raises(ValueError):
        recording_id("fixture-1", "")


def test_resume(run_dir: Path, inputs: RunInputs) -> None:
    """A new process can recover the checkpoint and history regardless of JSON key order."""
    hardware = {"device": "cpu"}
    state = {"checkpoint": "checkpoint-2", "next_shard": 3}
    history = [{"step": 2, "loss": 1.25}]
    save_run(run_dir, inputs, hardware=hardware, state=state, history=history)
    reordered = replace(inputs, config={"audio": {"hop": 3200, "sample_rate": 24000}})
    record = load_run(run_dir, reordered)
    assert run_dir.parent == RUNS_DIR
    assert record["output_dir"] == str(run_dir.resolve())
    assert record["hardware"] == hardware
    assert record["state"] == state
    assert record["history"] == history
    assert record["inputs"]["models"]["codec"]["revision"] == CODEC.revision

    history.append({"step": 3, "loss": 0.75})
    save_run(run_dir, reordered, hardware=hardware, state={"next_shard": 4}, history=history)
    updated = load_run(run_dir, inputs)
    assert updated["cache_key"] == record["cache_key"]
    assert updated["history"] == history
    assert updated["state"]["next_shard"] == 4


@pytest.mark.parametrize(
    "change",
    [
        {"config": {"audio": {"sample_rate": 16000, "hop": 3200}}},
        {"seeds": {"probe": 18}},
        {"data": {"fixture": "new-fingerprint"}},
        {"models": {"codec": replace(CODEC, revision="0" * 40)}},
        {"precision": "bfloat16"},
        {"software": {"torch": "2.15.0"}},
    ],
)
def test_stale_cache(run_dir: Path, inputs: RunInputs, change: dict) -> None:
    """Reject both reuse and overwrites after any relevant input changes."""
    path = save_run(run_dir, inputs, hardware={}, state={}, history=[])
    original = path.read_bytes()
    changed = replace(inputs, **change)
    with pytest.raises(ValueError, match="Stale"):
        load_run(run_dir, changed)
    with pytest.raises(ValueError, match="Stale"):
        save_run(run_dir, changed, hardware={}, state={}, history=[])
    assert path.read_bytes() == original


def test_inconsistent_record(run_dir: Path, inputs: RunInputs) -> None:
    """Check the saved inputs as well as the claimed cache key."""
    path = save_run(run_dir, inputs, hardware={}, state={}, history=[])
    record = json.loads(path.read_text())
    record["inputs"]["models"]["codec"]["revision"] = QWEN["0.6B"].revision
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="inconsistent"):
        load_run(run_dir, inputs)


def test_reject_escape(run_dir: Path, tmp_path: Path, inputs: RunInputs) -> None:
    """Reject a path that leaves runs/ through a directory symlink."""
    link = run_dir / "outside"
    link.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="under"):
        save_run(link, inputs, hardware={}, state={}, history=[])
    assert not (tmp_path / "run.json").exists()


@pytest.mark.integration
def test_dataset_and_trainer_state(run_dir: Path, inputs: RunInputs) -> None:
    """Keep Datasets fingerprints and recover Trainer state without copying its checkpoint."""
    from datasets import Dataset
    from transformers import TrainerState

    ids = [recording_id("fixture-1", stream) for stream in ("mix", "enrollment-A")]
    dataset = Dataset.from_dict({"recording_id": ids})
    inputs = replace(inputs, data={"train": dataset._fingerprint})
    checkpoint = run_dir / "checkpoint-2"
    checkpoint.mkdir()
    trainer = TrainerState(global_step=2, log_history=[{"step": 2, "loss": 1.25}])
    trainer.save_to_json(checkpoint / "trainer_state.json")
    save_run(run_dir, inputs, hardware={}, state={"checkpoint": checkpoint.name}, history=trainer.log_history)

    record = load_run(run_dir, inputs)
    state_file = run_dir / record["state"]["checkpoint"] / "trainer_state.json"
    resumed = TrainerState.load_from_json(state_file)
    assert resumed.global_step == 2
    assert record["history"] == resumed.log_history
    changed = dataset.select([0])
    new_inputs = replace(inputs, data={"train": changed._fingerprint})
    with pytest.raises(ValueError, match="Stale"):
        load_run(run_dir, new_inputs)
