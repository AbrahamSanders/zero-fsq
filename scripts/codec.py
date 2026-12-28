"""Frozen VibeVoice audio and latent I/O for reconstruction, training data and generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.nn import functional as F

from scripts.stack import CODEC

if TYPE_CHECKING:
    from transformers import VibeVoiceAcousticTokenizerModel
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
    """Load the pinned tokenizer in evaluation mode with all weights frozen."""
    from transformers import VibeVoiceAcousticTokenizerModel

    model = VibeVoiceAcousticTokenizerModel.from_pretrained(
        CODEC.repo_id, revision=CODEC.revision, dtype=dtype, local_files_only=local_files_only, token=False
    )
    model.to(device)
    return VibeVoice(model)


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
    """Expose one deterministic encoder for calibration and all recording types."""

    def __init__(self, model: VibeVoiceAcousticTokenizerModel):
        """Freeze the tokenizer independently of the quantizer and language model."""
        super().__init__()
        self.model = model
        self.eval().requires_grad_(False)

    @property
    def device(self) -> torch.device:
        """Device for input waveforms and the calibration probe."""
        return self.model.device

    @property
    def dtype(self) -> torch.dtype:
        """Codec precision, independent of the FP32 quantizer."""
        return self.model.dtype

    @torch.no_grad()
    def encode(
        self,
        audio: torch.Tensor,
        *,
        sample: bool = False,
        sample_rate: int = SAMPLE_RATE,
        stream: CodecStream | None = None,
        final: bool = False,
    ) -> EncodedAudio:
        """Encode [B, 1, samples] mono audio, padding only whole clips or the final chunk.

        Non-final streaming chunks must contain whole hops. All batch items share a length.
        """
        if sample:
            raise ValueError("VibeVoice encoding requires sample=False")
        if sample_rate != SAMPLE_RATE or audio.ndim != 3 or audio.shape[1] != 1 or not audio.is_floating_point():
            raise ValueError("Expected 24 kHz floating-point mono audio shaped [B, 1, samples]")
        valid_samples = audio.shape[-1]
        if not audio.shape[0] or not valid_samples:
            raise ValueError("Expected a nonempty audio batch")
        padding = -valid_samples % HOP
        if stream is not None:
            if stream.encoder_finished:
                raise ValueError("Start a new stream after the final encoder chunk")
            if padding and not final:
                raise ValueError("Non-final chunks must contain whole hops")
        if padding:
            audio = F.pad(audio, (0, padding))

        # The pinned encoder already returns time before channels, even for T == 64.
        waveform = audio.to(device=self.device, dtype=self.dtype)
        output = self.model.encode(
            waveform, sample=False, use_cache=stream is not None, padding_cache=stream.encoder_cache if stream else None
        )
        expected = (waveform.shape[0], waveform.shape[-1] // HOP, CHANNELS)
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
        frames = latents.to(device=self.device, dtype=self.dtype)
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
