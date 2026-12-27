"""Offline pin checks and the opt-in development model integration test."""

import json
import re
from pathlib import Path

import pytest

from scripts.stack import ASR, CODEC, DEVELOPMENT, DIARIZER, MAIN, QWEN, TRANSFORMERS_COMMIT


def test_checkpoint_pins() -> None:
    """All sizes must use Base snapshots and immutable revisions."""
    assert (DEVELOPMENT, MAIN) == ("0.6B", "1.7B")
    assert set(QWEN) == {"0.6B", "1.7B", "4B", "8B", "14B"}
    for size, checkpoint in QWEN.items():
        assert checkpoint.repo_id == f"Qwen/Qwen3-{size}-Base"
    for checkpoint in (*QWEN.values(), CODEC, ASR, DIARIZER):
        assert re.fullmatch("[0-9a-f]{40}", checkpoint.revision)
    assert re.fullmatch("[0-9a-f]{40}", TRANSFORMERS_COMMIT)


@pytest.mark.integration
def test_development_round_trip(tmp_path: Path) -> None:
    """Run the same CPU check as the CLI, using only the local model cache."""
    from scripts.check_stack import check_stack

    path = check_stack(tmp_path, local_files_only=True)
    record = json.loads(path.read_text())
    assert record["state"]["status"] == "passed"
    assert record["history"][0]["max_logit_error"] == 0
    assert record["inputs"]["models"]["lm_and_tokenizer"]["revision"] == QWEN[DEVELOPMENT].revision
