"""Frozen VibeVoice audio and latent I/O for reconstruction, training data and generation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from scripts.stack import CODEC

if TYPE_CHECKING:
    from transformers import VibeVoiceAcousticTokenizerFeatureExtractor, VibeVoiceAcousticTokenizerModel
    from transformers.models.vibevoice_acoustic_tokenizer.modeling_vibevoice_acoustic_tokenizer import (
        VibeVoiceAcousticTokenizerConv1dPaddingCache,
    )

SAMPLE_RATE = 24_000
HOP = 3_200
FRAME_RATE = SAMPLE_RATE / HOP
CHANNELS = 64


def load_codec(
    *, device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32, local_files_only: bool = False
) -> VibeVoice:
    """Load the frozen tokenizer and feature extractor from the same pinned revision."""
    from transformers import AutoFeatureExtractor, VibeVoiceAcousticTokenizerModel

    options = dict(revision=CODEC.revision, local_files_only=local_files_only, token=False)
    feature_extractor = AutoFeatureExtractor.from_pretrained(CODEC.repo_id, **options)
    model = VibeVoiceAcousticTokenizerModel.from_pretrained(CODEC.repo_id, dtype=dtype, **options)
    model.to(device)
    return VibeVoice(model, feature_extractor)


@dataclass
class CodecStream:
    """Allocate one pair of independent caches per recording or fixed batch.

    Reuse across chunks and intervening text. Start a new stream for a new recording.
    """

    recording_id: str
    encoder_cache: VibeVoiceAcousticTokenizerConv1dPaddingCache | None = None
    decoder_cache: VibeVoiceAcousticTokenizerConv1dPaddingCache | None = None
    encoder_finished: bool = False


@dataclass(frozen=True)
class EncodedAudio:
    """Native [B, T, 64] frames and samples per waveform before final right padding."""

    latents: torch.Tensor
    valid_samples: int


class VibeVoice(torch.nn.Module):
    """Frozen VibeVoice acoustic codec for offline and streaming experiments.

    Encode 24 kHz mono waveforms into continuous 64-channel latents at
    7.5 frames per second and decode those latents back into waveforms.

    The feature extractor handles waveform normalization and padding.
    Pass a CodecStream to preserve convolution caches across calls.
    """

    def __init__(
        self, model: VibeVoiceAcousticTokenizerModel, feature_extractor: VibeVoiceAcousticTokenizerFeatureExtractor
    ):
        """Freeze the tokenizer independently of the quantizer and language model."""
        super().__init__()
        self.model = model
        self.feature_extractor = feature_extractor
        if feature_extractor.pad_to_multiple_of != HOP:
            warnings.warn(
                f"VibeVoice feature extractor pad_to_multiple_of={feature_extractor.pad_to_multiple_of} "
                f"differs from the codec hop length of {HOP} samples",
                stacklevel=2,
            )
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def encode(
        self,
        audio: torch.Tensor,
        *,
        sample_rate: int = SAMPLE_RATE,
        sample: bool = False,
        stream: CodecStream | None = None,
        final: bool = False,
    ) -> EncodedAudio:
        """Encode [B, 1, samples] mono audio with the codec's standard feature extractor.

        Each call normalizes each waveform separately. Non-final streaming chunks
        must contain whole hops to keep padding out of the middle of the stream.
        Only the reconstruction diagnostics request native VAE sampling.
        """
        if sample_rate != SAMPLE_RATE or audio.ndim != 3 or audio.shape[1] != 1 or not audio.is_floating_point():
            raise ValueError("Expected 24 kHz floating-point mono audio shaped [B, 1, samples]")
        valid_samples = audio.shape[-1]
        if not audio.shape[0] or not valid_samples:
            raise ValueError("Expected a nonempty audio batch")
        if stream is not None:
            if stream.encoder_finished:
                raise ValueError("Start a new stream after the final encoder chunk")
            if valid_samples % HOP and not final:
                raise ValueError("Non-final chunks must contain whole hops")

        # The extractor takes a list of mono waveforms and right-pads after normalization.
        examples = audio[:, 0].float().cpu().numpy()
        inputs = self.feature_extractor(list(examples), sampling_rate=sample_rate)
        waveform = inputs.input_values.to(device=self.model.device, dtype=self.model.dtype)

        # The pinned encoder already returns time before channels, even for T == 64.
        output = self.model.encode(
            waveform,
            sample=sample,
            use_cache=stream is not None,
            padding_cache=stream.encoder_cache if stream else None,
        )
        expected = (audio.shape[0], (valid_samples + HOP - 1) // HOP, CHANNELS)
        if output.latents.shape != expected:
            raise ValueError(f"Expected latent shape {expected}, got {output.latents.shape}")
        if stream is not None:
            if output.padding_cache is None:
                raise RuntimeError("Missing VibeVoice encoder cache")
            stream.encoder_cache = output.padding_cache
            stream.encoder_finished = final
        return EncodedAudio(output.latents, valid_samples)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor, *, stream: CodecStream | None = None) -> torch.Tensor:
        """Decode [B, T, 64] to [B, 1, T * 3200]. Trim final padding only after concatenation."""
        if latents.ndim != 3 or latents.shape[-1] != CHANNELS or not latents.numel() or not latents.is_floating_point():
            raise ValueError("Expected floating-point latents shaped [B, T, 64] with B, T > 0")
        # VibeVoice takes the same layout it emits. Dequantized frames can arrive in FP32.
        frames = latents.to(device=self.model.device, dtype=self.model.dtype)
        output = self.model.decode(
            frames, use_cache=stream is not None, padding_cache=stream.decoder_cache if stream else None
        )
        expected = (frames.shape[0], 1, frames.shape[1] * HOP)
        if output.audio.shape != expected:
            raise ValueError(f"Expected waveform shape {expected}, got {output.audio.shape}")
        if stream is not None:
            if output.padding_cache is None:
                raise RuntimeError("Missing VibeVoice decoder cache")
            stream.decoder_cache = output.padding_cache
        return output.audio
