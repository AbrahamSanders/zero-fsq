"""Run the S01 compatibility check on CPU with the real development checkpoint."""

import argparse
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import (
    AutoModel,
    AutoModelForAudioFrameClassification,
    AutoModelForSpeechSeq2Seq,
    AutoTokenizer,
    CohereAsrV2ForConditionalGeneration,
    Nemotron3DiarizationForAudioFrameClassification,
    Qwen3ForCausalLM,
    VibeVoiceAcousticTokenizerModel,
)

from scripts.records import RunInputs, fingerprint, save_run
from scripts.stack import ASR, CODEC, DEVELOPMENT, DIARIZER, QWEN, experiment_versions, load_qwen


def check_model_classes() -> list[str]:
    """Exercise codec and evaluation dispatch without downloading their weights."""
    classes = []
    with torch.device("meta"):
        for auto, expected in (
            (AutoModel, VibeVoiceAcousticTokenizerModel),
            (AutoModelForSpeechSeq2Seq, CohereAsrV2ForConditionalGeneration),
            (AutoModelForAudioFrameClassification, Nemotron3DiarizationForAudioFrameClassification),
        ):
            config = expected.config_class()
            model = auto.from_config(config)
            if not isinstance(model, expected):
                raise TypeError(f"Expected {expected}, got {type(model)}")
            classes.append(expected.__name__)
    return classes


@torch.inference_mode()
def _round_trip(directory: Path, prompt: str, local_files_only: bool) -> dict[str, int | float]:
    """Compare fast tokenization and all FP32 logits before and after local serialization."""
    model, tokenizer = load_qwen(dtype=torch.float32, local_files_only=local_files_only)
    tokens = tokenizer(prompt, return_tensors="pt")
    model.eval()
    reference = model(**tokens).logits
    if not torch.isfinite(reference).all():
        raise ValueError("Nonfinite reference logits")

    # Both components must reload from the saved directory with no Hub access.
    tokenizer.save_pretrained(directory)
    model.save_pretrained(directory)
    del model
    restored = AutoTokenizer.from_pretrained(directory, use_fast=True, local_files_only=True)
    if not restored.is_fast or restored.get_vocab() != tokenizer.get_vocab():
        raise ValueError("Fast tokenizer vocabulary changed on reload")
    reloaded = restored(prompt, return_tensors="pt")
    torch.testing.assert_close(reloaded.input_ids, tokens.input_ids)
    decoded = restored.decode(reloaded.input_ids[0])
    if decoded != prompt:
        raise ValueError("Decoded text changed on reload")
    model = Qwen3ForCausalLM.from_pretrained(directory, local_files_only=True, dtype=torch.float32)
    model.eval()
    actual = model(**reloaded).logits
    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    error = (actual - reference).abs().max().item()
    return {"tokens": tokens.input_ids.numel(), "vocabulary": len(restored), "max_logit_error": error}


def check_stack(output_dir: Path, *, local_files_only: bool = False) -> Path:
    """Check the pinned stack and write evidence outside the checkout."""
    prompt = "A: Hello.\nB: Hi!"
    versions = experiment_versions()
    versions["python"] = platform.python_version()
    versions["torch_build"] = str(torch.__version__)
    inputs = RunInputs(
        config={"stage": "S01", "device": "cpu", "size": DEVELOPMENT},
        seeds={"torch": 0},
        data={"prompt": fingerprint(prompt)},
        models={"lm_and_tokenizer": QWEN[DEVELOPMENT], "codec": CODEC, "asr": ASR, "diarizer": DIARIZER},
        precision="float32",
        software=versions,
    )
    capabilities = torch.cpu.get_capabilities()
    hardware = {
        "cpu": capabilities.get("cpu_name", platform.processor()),
        "architecture": platform.machine(),
        "threads": torch.get_num_threads(),
        "gpus_used": 0,
    }
    save_run(output_dir, inputs, hardware=hardware, state={"status": "running"}, history=[])

    # Verify class support separately from the real Qwen checkpoint.
    torch.manual_seed(inputs.seeds["torch"])
    classes = check_model_classes()
    with TemporaryDirectory(dir=output_dir) as directory:
        metrics = _round_trip(Path(directory), prompt, local_files_only)
    state = {"status": "passed", "checked_on_meta": classes}
    return save_run(output_dir, inputs, hardware=hardware, state=state, history=[metrics])


def main() -> None:
    """Run from the checkout with python -m scripts.check_stack."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--local-files-only", action="store_true", help="Use the cached development snapshot")
    args = parser.parse_args()
    path = check_stack(args.output_dir, local_files_only=args.local_files_only)
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
