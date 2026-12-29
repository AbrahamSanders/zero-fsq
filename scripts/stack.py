"""Pinned public snapshots and loaders shared by the experiments."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING

from packaging.requirements import Requirement

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedTokenizerBase, Qwen3ForCausalLM


@dataclass(frozen=True)
class Checkpoint:
    """Identify a Hub snapshot by its repository and full commit ID."""

    repo_id: str
    revision: str


# Upstream source for the Transformers release in requirements.txt.
TRANSFORMERS_COMMIT = "7c10499824af65dad91c0f7e0122ab6282d5994c"
DEVELOPMENT = "0.6B"
MAIN = "1.7B"
QWEN = {
    "0.6B": Checkpoint("Qwen/Qwen3-0.6B-Base", "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"),
    "1.7B": Checkpoint("Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
    "4B": Checkpoint("Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"),
    "8B": Checkpoint("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"),
    "14B": Checkpoint("Qwen/Qwen3-14B-Base", "0b0bd3732e2c374d483664439ea334928b65f304"),
}
CODEC = Checkpoint("microsoft/VibeVoice-AcousticTokenizer", "f0643be7cab5b9c91c6f0038e3b8dde13e3e107e")
ASR = Checkpoint("CohereLabs/cohere-transcribe-2.0", "e7a14c47621a0b2f905fe22e42f601ac0e218201")
DIARIZER = Checkpoint("nvidia/Nemotron-3-Diarization", "52a432672732425e4c19765b9fec9b5810e6f4ba")


def experiment_versions(*, sweep: bool = False) -> dict[str, str]:
    """Record installed versions and reject a mismatch with the shared experiment pins."""
    versions = {}
    manifest = Path(__file__).with_name("requirements.txt")
    lines = manifest.read_text().splitlines()
    if sweep:
        lines += manifest.with_name("requirements-sweep.txt").read_text().splitlines()
    for line in lines:
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(line)
        installed = version(requirement.name)
        if installed not in requirement.specifier:
            raise RuntimeError(f"Expected {requirement}, found {installed}")
        versions[requirement.name] = installed
    try:
        versions["pytest"] = version("pytest")
    except PackageNotFoundError:
        pass  # Test tooling is optional on experiment hosts.
    versions["transformers_commit"] = TRANSFORMERS_COMMIT
    return versions


def load_qwen(
    size: str = DEVELOPMENT, *, dtype: torch.dtype | str = "auto", local_files_only: bool = False
) -> tuple[Qwen3ForCausalLM, PreTrainedTokenizerBase]:
    """Load the unmodified LM and fast tokenizer from one pinned Base snapshot on CPU."""
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    checkpoint = QWEN[size]
    options = dict(revision=checkpoint.revision, local_files_only=local_files_only, token=False)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint.repo_id, use_fast=True, **options)
    if not tokenizer.is_fast:
        raise ValueError(f"Expected a fast tokenizer for {checkpoint.repo_id}")
    model = Qwen3ForCausalLM.from_pretrained(checkpoint.repo_id, dtype=dtype, **options)
    return model, tokenizer
