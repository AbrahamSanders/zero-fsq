"""Temporary output directories for experiment and stack tests."""

from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from scripts import RUNS_DIR


@pytest.fixture
def run_dir() -> Iterator[Path]:
    """Remove test outputs, including any serialized model weights, after each check."""
    RUNS_DIR.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=RUNS_DIR, prefix="test-") as directory:
        yield Path(directory)
