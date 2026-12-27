"""Offline pin checks and the opt-in development model integration test."""

import re
from pathlib import Path

import pytest

from scripts.stack import (
    ASR,
    CODEC,
    DEVELOPMENT,
    DIARIZER,
    MAIN,
    QWEN,
    TRANSFORMERS_COMMIT,
    experiment_versions,
    load_qwen,
)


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
def test_experiment_versions() -> None:
    """Check the installed experiment dependencies against the shared pins."""
    experiment_versions()


@pytest.mark.integration
def test_model_classes() -> None:
    """Verify codec and scorer dispatch without downloading their weights."""
    import torch
    from transformers import (
        AutoModel,
        AutoModelForAudioFrameClassification,
        AutoModelForSpeechSeq2Seq,
        CohereAsrV2ForConditionalGeneration,
        Nemotron3DiarizationForAudioFrameClassification,
        VibeVoiceAcousticTokenizerModel,
    )

    with torch.device("meta"):
        for auto, expected in (
            (AutoModel, VibeVoiceAcousticTokenizerModel),
            (AutoModelForSpeechSeq2Seq, CohereAsrV2ForConditionalGeneration),
            (AutoModelForAudioFrameClassification, Nemotron3DiarizationForAudioFrameClassification),
        ):
            config = expected.config_class()
            model = auto.from_config(config)
            assert isinstance(model, expected)


@pytest.mark.integration
def test_development_round_trip(run_dir: Path) -> None:
    """Require identical fast tokenization and finite FP32 logits after a local reload."""
    import torch
    from transformers import AutoTokenizer, Qwen3ForCausalLM

    # Establish the reference with the cached development checkpoint on CPU.
    prompt = "A: Hello.\nB: Hi!"
    model, tokenizer = load_qwen(dtype=torch.float32, local_files_only=True)
    tokens = tokenizer(prompt, return_tensors="pt")
    model.eval()
    with torch.inference_mode():
        reference = model(**tokens).logits
    assert torch.isfinite(reference).all()

    # Reload both components from the temporary export, independently of the Hub.
    tokenizer.save_pretrained(run_dir)
    model.save_pretrained(run_dir)
    del model
    restored = AutoTokenizer.from_pretrained(run_dir, use_fast=True, local_files_only=True)
    assert restored.is_fast
    assert restored.get_vocab() == tokenizer.get_vocab()
    reloaded = restored(prompt, return_tensors="pt")
    torch.testing.assert_close(reloaded.input_ids, tokens.input_ids)
    decoded = restored.decode(reloaded.input_ids[0])
    assert decoded == prompt

    model = Qwen3ForCausalLM.from_pretrained(run_dir, local_files_only=True, dtype=torch.float32)
    model.eval()
    with torch.inference_mode():
        actual = model(**reloaded).logits
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
