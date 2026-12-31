# Zero-FSQ: Training-Free Per-Channel Softsign Scalar Quantization for Audio Language Models

## 1. Motivation

### Background & Problem

Audio Language Modeling (ALM) typically involves training an autoregressive language model (LM) to predict future audio tokens derived from neural audio codecs. These tokens are discretized from continuous codec encoder latents using vector quantization (VQ, RVQ) or scalar quantization (FSQ, GFSQ).

#### VQ / RVQ

Vector Quantization (VQ) and [Residual Vector Quantization (RVQ)](https://arxiv.org/abs/2210.13438) compress continuous encoder latents by mapping them to a finite set of learned codebook vectors, and the audio tokens are indices in these codebooks. These methods require codebook training and can introduce reconstruction artifacts when applied to out-of-distribution audio. RVQ improves precision by iteratively quantizing the residual error across multiple codebooks. The tradeoff is that each frame now produces multiple tokens, and the residual presented to each successive quantizer depends on the preceding selections.

An audio language model that predicts a flat sequence of these tokens takes several autoregressive steps to advance one frame of audio. Alternatives include [delayed multi-token prediction](https://arxiv.org/abs/2306.05284) and separating temporal and depth decoding into distinct stages. In each case, the LM must account for dependencies between the tokens within a frame.

#### FSQ / GFSQ

Standard [Finite Scalar Quantization (FSQ)](https://arxiv.org/abs/2309.15505) and [Grouped FSQ (GFSQ)](https://huggingface.co/LiquidAI/Liquid-Codec) discretize continuous encoder latents by independently quantizing the scalar values of each latent dimension into bins (levels). Each token indexes a combination of levels across the latent dimensions. Packing all $D$ dimensions into one token leads to combinatorial growth of the vocabulary ($L^D$ for $L$ levels per dimension), so practical implementations often reduce the effective dimensionality via learned bottlenecks.

GFSQ partially mitigates this by grouping multiple latent dimensions together before quantization, reducing the combinatorial growth at the cost of introducing additional tokens per audio frame. In a GFSQ implementation with $K$ equal-sized groups, an audio language model predicts $K$ tokens from codebooks of size $L^{D_{\mathrm{group}}}$, where $D_{\mathrm{group}}=D/K$. Each group quantizes its own coordinates directly. Because no group quantizes another group's residual, all groups can be predicted in parallel. The values of those groups may still be statistically dependent.

Even a group of four dimensions at 25 levels per dimension would require $25^4=390{,}625$ possible tokens. Reducing the levels to $[8,7,6,6]$ brings this down to $8\times7\times6\times6=2{,}016$ tokens per group. Thus the choice of group size, quantization precision and number of latent dimensions all affect the size of the LM head. Learned down- and up-projections give GFSQ a way to manage this tradeoff.

#### Codec Adaptation

When applying VQ/RVQ or FSQ/GFSQ to a pretrained continuous audio codec, we would like to keep using the original decoder. That decoder was trained on continuous encoder latents. If quantization changes their distribution substantially, we may need to train a mapping back into the original latent space or fine-tune the decoder to maintain audio fidelity.

In principle, sufficiently high-resolution RVQ could keep the quantization error small enough for the pretrained decoder. Autoregressively modeling such fine-grained RVQ becomes increasingly expensive as we add codebooks. FSQ and GFSQ introduce an additional consideration. A nonlinear function such as $\tanh$ typically maps the projected latents into a fixed range before rounding. The pretrained decoder expects the original scale, and applying $\operatorname{arctanh}$ directly to a rounded endpoint of $-1$ or $1$ gives an unbounded result. We can keep the reconstruction grid strictly inside those endpoints. Section 4 tests this approach alongside softsign at the same maximum reconstructed magnitude.

#### Continuous Latent Prediction

Recent work has explored avoiding the quantization bottleneck altogether by predicting continuous latent representations directly. This pairs an autoregressive LM with continuous encoder latent projection on input and diffusion, flow-matching, or VAE-style heads for sampling the next continuous latent. For example, [VibeVoice](https://arxiv.org/abs/2508.19205) conditions a diffusion head on the LM hidden state. This avoids discretization but introduces a separate sampling network and, with iterative denoising, multiple sampling steps per frame. [Continuous Audio Language Models (CALM)](https://arxiv.org/abs/2509.06926) also describes a one-step continuous sampler. This gives us a way to compare categorical and continuous prediction while keeping one backbone pass and one sampling step per frame.

#### Problem Summary

Consider applying a pretrained continuous audio codec such as [`microsoft/VibeVoice-AcousticTokenizer`](https://huggingface.co/microsoft/VibeVoice-AcousticTokenizer) ($D=64$, 7.5 Hz, causal encoder and decoder, `vae_std = 0.625`) to audio language modeling. At 7.5 Hz, five minutes of audio occupy only 2,250 codec frames. We would like to preserve that low rate in the language model while retaining as much of the decoder's reconstruction quality as possible.

Can we do this with a discrete language model, without first collecting calibration audio, training up- and down-projection bottlenecks or adapting the codec decoder?

We propose **Zero-FSQ (ZFSQ)** to predict high-precision quantized latents from pretrained continuous codecs with zero quantizer training, zero decoder adaptation, a small added LM vocabulary and standard multinomial sampling with temperature.

### Core Idea: Extreme-Grouping ($D \times 1$) Training-Free Scalar Quantization

ZFSQ takes GFSQ to its logical extreme. We treat each of the $D$ native encoder channels as its own 1D group ($D$ groups of size 1) quantized to $L$ discrete levels. This removes the need to project the latent into a lower-dimensional bottleneck or pack several dimensions into a single combinatorial token. We also replace FSQ's $\tanh$ normalization prior to rounding with **algebraic softsign**. For an encoder value $z_i$ with scale $s_i$, the transform $z_i/(s_i+|z_i|)$ compresses large magnitudes while reserving more precision for values near zero. Its inverse maps the selected levels back to the original channel scale.

* **Zero quantizer training & zero decoder fine-tuning.** We preserve all 64 native channels at $L=25$ levels each. The unmodified pretrained codec decoder consumes the dequantized latents $\hat z\in\mathbb R^D$ directly. The reconstruction experiments measure how much fidelity we lose to clipping and rounding.
* **Compact flat vocabulary.** The total audio vocabulary is $V_{\text{audio}}=D\times L$ (for VibeVoice, $64\times25=1{,}600$ rows). The LM selects one of 25 levels for each channel. It can represent $25^{64}$ different combinations using those 1,600 output rows.
* **Multimodal categorical sampling & serving compatibility.** A single standard flat `lm_head` produces $D$ parallel $L$-way categorical distributions per audio step. Each distribution can assign probability to several distinct levels. We sample all 64 channels and feed their combined embedding back at one sequence position. This requires access to raw logits and per-step input embeddings in the serving engine.

“Training-free” refers to discretizing the pretrained codec. The language model, its audio input projection and its new output rows still require training. The proposed system is **M1**. Section 4 compares it with a trained GFSQ bottleneck (**M2**) and a continuous CALM head (**M3**).

### Preliminary Empirical Validation (`VibeVoice-AcousticTokenizer`)

A key requirement for ZFSQ's success is choosing an appropriate scale for each channel. We measure the 99.9th percentile of each channel's absolute value and use this as its characteristic scale $s_i$. Too small a range clips peaks, while too large a range leaves fewer levels to distinguish common values near zero. Traditionally, per-channel scaling factors would be calibrated on real audio data. ZFSQ uses a synthetic $1/f$ pink-noise probe. A single forward pass of the probe through the encoder suffices to determine the per-channel scales $s_i$.

To validate this, we conducted SI-SDRi sweeps across $L=3,\ldots,64$ relative to unquantized VibeVoice reconstructions, comparing linear clamping with softsign normalization and real-audio with synthetic pink-noise calibration. For original audio $x$, encoder latents $z$ and frozen decoder $D_{\mathrm{dec}}$, we measure the change in scale-invariant signal-to-distortion ratio due to quantization.

$$
\mathrm{SI\text{-}SDRi}
=\mathrm{SI\text{-}SDR}(D_{\mathrm{dec}}(\hat z),x)
-\mathrm{SI\text{-}SDR}(D_{\mathrm{dec}}(z),x).
$$

A score of $0$ dB means parity with the continuous codec reconstruction. The preliminary real-audio reference uses the same clips for calibration and scoring.

1. **Perceptual knee with linear clamping & real-audio calibration.** Informal listening placed the perceptual knee near $L=8$, where the linear curve is approximately $-2.8$ dB. Reconstruction continues to improve as $L$ increases, with diminishing gains beyond about 24 levels. **$L=25$** provides an odd-level grid with an exact zero at index 12 and approximately $-0.5$ dB SI-SDRi.

   ![SI-SDRi vs. L for linear clamping with real-audio calibration](sisdri_vs_L_with_errorbars.png)

2. **Data-free $1/f$ pink-noise probe and algebraic softsign.** Hard linear clamping to $\pm s_i$ with scales calibrated on synthetic pink noise plateaus near $-3$ dB. One possible explanation is that the probe underestimates peaks in real audio. Increasing $L$ puts more levels inside the same interval, so it cannot recover values clipped at its endpoints.

   Softsign with a wider range substantially improves SI-SDRi under the synthetic pink-noise probe. This comparison changes both the clipping threshold and the spacing of the levels. The matched-range comparisons in Section 4 separate these effects. The vertical marker at $L=17$ in this first comparison predates the choice of $L=25$ for the LM study.

   ![SI-SDRi vs. L for linear clamping and softsign under both calibration methods](sisdri_vs_L_linear_clamp_vs_softsign.png)

   With **30 seconds of synthetic pink noise** and softsign limit $\alpha=0.75$, each channel can reconstruct values out to $\pm3s_i$. This reduces clipping relative to the original linear clamp. At $L=25$, SI-SDRi is approximately $-0.5$ dB, within about $0.1$ dB of the linear real-audio reference. The curves for $\alpha$ between $0.65$ and $0.9$ are close near this operating point. The [source script](si_sdri.py) reuses a single pink-noise realization across the sweep.

   ![SI-SDRi vs. L for the softsign alpha sweep](sisdri_vs_L_alpha_sweep.png)

3. **Per-channel scaling versus a global constant.** Could we dispense with the probe altogether? With $\alpha=0.75$, a uniform global scale of $c=2.0$ across all 64 channels plateaus near $-6.2$ dB. The per-channel pink-noise curve reaches approximately $-3.6$ dB at $L=8$ and approaches parity as $L$ increases. This comparison motivates testing additional global scales before drawing a general conclusion about the need for per-channel calibration.

   ![SI-SDRi vs. L for a constant scale and per-channel pink-noise calibration](sisdri_vs_L_const_vs_pink.png)

These results address the first half of the proposal. In every reconstruction above, all 64 indices come from the same real encoder frame. During generation the LM must produce all 64 indices itself. Whether independently sampled levels combine into natural-sounding speech is a separate empirical question.

---

## 2. Quantizer Implementation Specification

### Mathematical Formulation

Given continuous encoder latents $z\in\mathbb R^{\dots\times D}$ ($D=64$), we quantize each frame using per-channel scales $s\in\mathbb R_{>0}^D$, $L=25$ levels and a fixed range multiplier $r=3$. The range multiplier expresses the largest representable magnitude in units of $s_i$. For softsign, it is related to the squash limit $\alpha$ by

$$
\alpha=\frac{r}{1+r},\qquad r=\frac{\alpha}{1-\alpha}.
$$

Thus $r=3$ corresponds to $\alpha=0.75$. The synthetic probe determines $s_i$. We fix $r$ in advance and use the real-audio sweeps to assess robustness to this choice.

1. **Calibration (data-free $1/f$ pink-noise probe)**

   * Generate 30 seconds of white Gaussian noise at 24 kHz, padded to a multiple of 3,200 samples. Apply a $1/\sqrt{\max(f,80\,\mathrm{Hz})}$ spectral filter in the FFT domain. Scale the resulting waveform to a standard deviation of 0.08 as in the reference module.
   * Run `model.encode(pink, sample=False).latents` and compute $s_i=\max(10^{-5},\operatorname{quantile}_{0.999}(|z_{\cdot,i}|))$. At 7.5 Hz the probe produces 225 frames, so the linearly interpolated 99.9th percentile falls between the two largest absolute values in each channel. Freeze these scales for encoding, dequantization, ordinal supervision and export.

2. **Encoding ($z\rightarrow c\in\{0,\ldots,L-1\}^D$)**

   Apply softsign to each scaled coordinate, clamp the result and round to the nearest of $L$ evenly spaced levels in the compressed domain.

   $$
   y_i=\operatorname{clamp}\!\left(\frac{z_i}{s_i+|z_i|},-\alpha,+\alpha\right),\qquad
   c_i=\operatorname{round}\!\left(\frac{y_i+\alpha}{2\alpha}(L-1)\right).
   $$

3. **Dequantization ($c\rightarrow\hat z\in\mathbb R^D$)**

   For each level $k=0,\ldots,L-1$, recover its compressed value $u_k$ and apply the inverse softsign to obtain the reconstruction value $v_{i,k}$.

   $$
   u_k=\left(\frac{2k}{L-1}-1\right)\alpha
      =\bigl(2k-(L-1)\bigr)\frac{\alpha}{L-1},\qquad
   v_{i,k}=\frac{s_i u_k}{1-|u_k|},\qquad
   \hat z_i=v_{i,c_i}.
   $$

   The two expressions for $u_k$ are algebraically equivalent. The implementation centers the index before scaling to avoid rounding the intermediate fraction $2k/(L-1)$. With $L=25$ and $\alpha=0.75$, the scale factor is exactly $1/32$, so every compressed grid point is exactly representable in FP32. For example, $u_{20}=(40-24)/32=0.5$.

   Setting $\alpha=0.75$ keeps $1-|u_k|\geq0.25$ and bounds the reconstructed magnitude at $3s_i$. For example, $z_i=s_i$ maps to index 20 and reconstructs exactly. Both $3s_i$ and $4s_i$ map to index 24 and reconstruct as $3s_i$. The inverse recovers the selected grid value, while the original value may have been rounded or clipped.

### Reference PyTorch Module

`ZeroFSQ` depends only on PyTorch. For pink-noise calibration, pass a codec model with `device`, `dtype` and an `encode(..., sample=False)` method that returns an object with `latents`. The experiments use `VibeVoiceAcousticTokenizerModel`.

```python
import torch


class ZeroFSQ(torch.nn.Module):
    def __init__(self, num_channels: int = 64, num_levels: int = 25, alpha: float = 0.75):
        super().__init__()
        self.num_channels = num_channels
        self.num_levels = num_levels
        self.alpha = alpha
        self.register_buffer("scales", torch.ones(num_channels))

    @torch.no_grad()
    def calibrate_from_pink_noise(
        self,
        model: torch.nn.Module,
        sr: int = 24000,
        duration_sec: float = 30.0,
        percentile: float = 0.999,
        target_rms: float = 0.08,
    ):
        n_samples = ((int(sr * duration_sec) + 3199) // 3200) * 3200
        white = torch.randn(1, 1, n_samples, device=model.device, dtype=torch.float32)
        freqs = torch.fft.rfftfreq(n_samples, d=1.0 / sr, device=model.device)
        pink_filter = 1.0 / torch.sqrt(freqs.clamp(min=80.0))
        pink = torch.fft.irfft(torch.fft.rfft(white) * pink_filter, n=n_samples)
        pink = pink * (target_rms / (pink.std() + 1e-8))

        enc = model.encode(pink.to(model.dtype), sample=False)
        z = enc.latents.transpose(1, 2) if enc.latents.shape[1] == self.num_channels else enc.latents
        scales = torch.quantile(z.reshape(-1, self.num_channels).abs().float(), percentile, dim=0)
        self.scales.copy_(scales.clamp(min=1e-5))

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        """z: [..., D] float -> [..., D] int64 in {0, ..., L-1}"""
        s = self.scales.to(device=z.device, dtype=z.dtype)
        y = torch.clamp(z / (s + z.abs()), -self.alpha, self.alpha)
        norm = (y + self.alpha) / (2.0 * self.alpha)
        return torch.round(norm * (self.num_levels - 1)).long()

    def decode(self, indices: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """indices: [..., D] int64 -> [..., D] float de-quantized latent"""
        s = self.scales.to(device=indices.device, dtype=torch.float32)
        centered = 2 * indices.float() - (self.num_levels - 1)
        y_hat = centered * (self.alpha / (self.num_levels - 1))
        reconstructed = (s * y_hat) / (1.0 - y_hat.abs())
        return reconstructed.to(dtype=dtype)
```

---

## 3. Proposed Audio Language Model Architecture

The main comparison uses `Qwen/Qwen3-1.7B-Base` and its matching tokenizer with the pretrained VibeVoice-AcousticTokenizer and its 64-dimensional continuous latent. Use `Qwen/Qwen3-0.6B-Base` for development and automated integration tests. Optional scaling experiments use `Qwen/Qwen3-4B-Base`, `Qwen/Qwen3-8B-Base` or `Qwen/Qwen3-14B-Base`. Always pair the model and tokenizer from the same Base checkpoint. The architecture below describes ZFSQ (M1). Section 4 specifies how the input representation and acoustic output change for M2 and M3.

### Vocabulary & LM Head Extension

* **Text vocabulary & control tokens.** The existing Qwen3 vocabulary is retained. We add three core control tokens for free audio generation. `<|begin_audio|>` marks entry into an audio segment, `<|audio|>` indicates that the current position carries one acoustic frame, and `<|end_audio|>` marks the end of the segment. The conversation task in Section 4 adds `<|enrollment|>`, `<|summary|>` and `<|end_header|>`. Let $N_{\text{text}}$ denote the exclusive upper bound of the text and control region after these additions.
* **Audio tokens.** The $N_{\text{audio}}=D\times L=64\times25=1{,}600$ acoustic rows occupy indices `N_text .. N_text + N_audio - 1`. Each block of 25 rows belongs to one channel.
* **Tensor Core alignment.** Pad the total `vocab_size` to the next multiple of 64 or 128. Exclude all unused rows from the output distributions, including any unused IDs in the original vocabulary.
* **Single flat LM head.** Resize the pretrained LM head, preserving the weights for the original vocabulary. The text and control logits occupy `logits[..., :N_text]`. The acoustic logits correspond exactly to `logits[..., N_text:N_text + N_audio]`, excluding trailing alignment rows. During training, apply the relevant rows of this same head only at the positions that need them. The full logit vector remains available at inference.
* **Single flat embedding table.** Resize the existing pretrained embedding lookup table to `[vocab_size, d_model]`, preserving the pretrained embeddings for the original vocabulary.
* **No tied embeddings.** Token embeddings and the LM head should not share parameters, since the training-time linear audio input projector will be folded into the embedding matrix at export time. If the pretrained LM checkpoint contains tied embeddings, untie them before extending the embedding table for audio tokens.

### Training-Time Input Projection vs. Inference-Time Embedding Folding

1. **Training time (linear up-projection)**

   * Just as we typically do for text, pre-tokenize audio offline into integer indices $c\in\{0,\ldots,24\}^{B\times T\times64}$, where $B$ is the batch size and $T$ is the sequence length. In interleaved sequences, only acoustic frame positions carry active channel targets.
   * For each audio frame during training, dequantize the indices following Section 2 and pass $\hat z\in\mathbb R^{64}$ through a single linear projector. Optional input jitter perturbs the input indices by one level on about 10% of channels, keeping them in range and leaving the targets unchanged.

   $$
   h_0=W_{\text{in}}\hat z+b_{\text{in}},\qquad W_{\text{in}}\in\mathbb R^{d_{\text{model}}\times64}.
   $$

   This gives the LM access to VibeVoice's ordered scalar values from step zero and avoids learning 1,600 unrelated audio embeddings from scratch.

2. **Export and inference time (exact algebraic projector folding)**

   Let $w_i$ be column $i$ of $W_{\text{in}}$ and $v_{i,k}$ the reconstruction value for level $k$ of channel $i$. The projected input decomposes into 64 contributions.

   $$
   W_{\text{in}}\hat z+b_{\text{in}}
   =\sum_{i=0}^{63}\left(v_{i,c_i}w_i+\frac{b_{\text{in}}}{64}\right).
   $$

   Fold these contributions into `embed_tokens` once at checkpoint export.

   $$
   \mathrm{embed\_tokens}[N_{\text{text}}+25i+k]
   =v_{i,k}w_i+\frac{b_{\text{in}}}{64}.
   $$

   Summing one row per channel reproduces the training-time affine projection. The exported M1 checkpoint can therefore omit the standalone input projector. The output rows of `lm_head` remain unchanged.

### Inference Procedure

Each audio frame occupies one autoregressive position. The model first decides whether to emit another frame. If it continues, the 64 channel distributions determine the contents of that frame. A single forward pass supplies both the control and acoustic logits.

For batched generation, left-pad the prompts and mask padding from attention. Number each sequence’s real positions from zero, starting at its first unpadded token. During cached decoding, append one position per active sequence per step and advance from its true prefix length.

* **Text inference step.** Mask the text and control logits to valid text-mode choices and sample one token using temperature and top-p. Set these independently of the acoustic sampling parameters. If it is `<|begin_audio|>`, enter audio mode at the next timestep. Begin and end markers use their own input embeddings.
* **Audio inference step.**
  1. Choose greedily between `<|audio|>` and `<|end_audio|>`. If the latter wins, exit audio mode without emitting a frame.
  2. For `<|audio|>`, reshape the acoustic slice from the same hidden state to `[B, 64, 25]`. Apply temperature and top-p sampling independently along each channel's level axis. If multinomial sampling returns `[B, 64, 1]`, remove only the trailing singleton dimension to obtain `[B, 64]`.
  3. Dequantize these local indices and send the resulting 64-dimensional frame to the codec decoder for streaming playback.
  4. For the next LM input, add the offset `N_text + 25 * i` to channel $i$'s local index. Look up the 64 active embedding rows, producing `[B, 64, d_model]`, and sum over channels to obtain `[B, d_model]`. This vector occupies the `<|audio|>` position. No additional transformer step is needed for the marker.

Given the hidden state $h_t$ of the preceding prefix, the conditional distribution over one M1 frame factors as

$$
p_\theta(\mathbf c_t\mid h_t,\mathrm{continue})
=\prod_{i=0}^{63}p_\theta(c_{t,i}\mid h_t,\mathrm{continue}).
$$

All channels see the same context, and each can represent multiple likely levels. If two channels must vary together even after conditioning on that context, independent draws can combine levels from different plausible continuations. We will evaluate parallel prediction directly and defer any auxiliary network that conditions one channel on previously sampled channels.

### Inference Engine Compatibility

The proposed architecture retains the base Qwen3 transformer and a single flat LM head. Using an optimized serving engine such as vLLM or llama.cpp requires an interface that returns raw logits and accepts a new input embedding at every decoding step while preserving the sequence cache. The generation loop must apply the control mask, sample several channels and sum their embeddings. Support for prompt embeddings alone is insufficient for this procedure.

### Loss Function

At training time, the ground-truth prefix determines whether we are in text or audio mode. We apply the same restrictions on the allowed outputs as at inference. The fixed next target determines the active losses. All positions can be evaluated in parallel under teacher forcing, without greedy decoding or sampling.

For training and validation, **mask every target before the first speaker identity token after `<|end_header|>`**. Supervise that token and all subsequent valid targets according to the table below. If the window starts partway through an audio segment, the leading frames and their `<|end_audio|>` marker provide context for later predictions. They have no loss of their own. Exclude padding from all losses.

| State before prediction | Ground-truth target | Supervision | Next state |
|---|---|---|---|
| Text | Ordinary text or valid task control | Text cross-entropy | Text |
| Text | `<\|begin_audio\|>` | Text cross-entropy | Audio |
| Audio | `<\|audio\|>` and its frame | Binary control cross-entropy and acoustic loss | Audio |
| Audio | `<\|end_audio\|>` | Binary control cross-entropy only | Text |

For example, a complete supervised segment containing three frames gives one text-mode decision to begin audio, four binary decisions (three continuations and one termination), and three sets of acoustic targets. The 64 targets in each frame all come from the same encoder timestep. The ground-truth frame supplies the input embedding for the next prediction.

Average each component over its own valid positions across the full optimizer update. The total loss is

$$
\mathcal L=\mathcal L_{\mathrm{text}}
+\lambda_{\mathrm{control}}\mathcal L_{\mathrm{continue/stop}}
+\lambda_{\mathrm{audio}}\mathcal L_{\mathrm{audio}}.
$$

The two outer weights control the relative contributions of the tasks. Document their settings for all three systems.

#### M1 — Per-channel cross-entropy and ordinal supervision

For $F$ supervised frame targets, reshape the selected acoustic logits to `[F, 64, 25]` and compute 64 separate 25-way cross-entropies (CE) per frame. The levels have an inherent order. Suppose the target is level 24. If two predictions place the same probability on 24, CE gives them the same loss even if one concentrates the remaining mass on 23 and the other on 3. We add an ordinal term to reflect how far that probability mass lies from the target on the dequantized scale.

For channel $i$ of one supervised frame, let $p_{i,k}$ be its predicted level probabilities under the ordinary training softmax, with ground-truth level $c_i$. Define

$$
F_{i,k}=\sum_{j=0}^{k}p_{i,j},
\qquad
a_{i,k}=\frac{v_{i,k+1}-v_{i,k}}{v_{i,L-1}-v_{i,0}}.
$$

Use the normalized [continuous ranked probability score](https://web.stanford.edu/class/stats311/lecture-notes.pdf) (CRPS, Example 11.2.6) on the discrete reconstruction grid. Its observation is the quantized target $v_{i,c_i}$.

$$
\mathrm{CRPS}_i=\sum_{k=0}^{L-2} a_{i,k}
\left(F_{i,k}-\mathbf 1[c_i\le k]\right)^2.
$$

The $L-1$ positive interval weights sum to one. The common factor $s_i$ cancels within each channel, so at a fixed $L,r$ all 64 channels share one vector of weights. This formulation accounts for unequal distances between adjacent softsign levels and permits multiple modes.

$$
\mathcal L_{\mathrm{audio}}^{\mathrm{M1}}=
\mathbb E_{\text{valid frames}}\left[
\frac{1}{64}\sum_{i=0}^{63}
\left(-\log p_{i,c_i}+\lambda_{\mathrm{ord}}\,\mathrm{CRPS}_i\right)
\right].
$$

Use $\lambda_{\mathrm{ord}}=0.5$ for the main M1 run. Log CE and normalized CRPS separately. The ordinal term affects the training gradients only. The model still produces a 25-way categorical distribution per channel at inference.

#### M2 and M3

M2 uses the mean categorical CE over eight groups per valid frame. A packed group index represents four coordinates and has no natural scalar ordering. M3 uses the continuous CALM loss described in Section 4. All three systems share the text and binary control objectives.

---

## 4. Experimental Framework

### Quantizer Validation

We will repeat the empirical validation described in Section 1 on a larger scale. We will perform SI-SDRi sweeps across $L=3,\ldots,64$ relative to unquantized VibeVoice-AcousticTokenizer reconstructions of speech and non-speech audio. The goal is to characterize how reconstruction quality varies with quantization precision and to assess the proposed operating point ($L=25$, $r=3$) across a wide range of audio content. The codec stays frozen throughout.

Google's [AudioSet](https://research.google.com/audioset/dataset/index.html) contains labeled audio clips spanning a wide range of sound events. From the [AudioSet collection on Hugging Face](https://huggingface.co/datasets/agkphysics/AudioSet), we will randomly sample 30 hours of audio and report the curves separately for each content type.

- 10 hours of speech
- 10 hours of music
- 10 hours of other (environmental) sounds

**Calibration source.** Hold the quantizer and the range multiplier $r$ fixed while varying the source of the channel scales $s_i$.

- **Pink noise.** Use the single synthetic probe in Section 2 for every content type.
- **Real audio.** Estimate the same per-channel percentile from the pooled collection and from each individual subset. Identify scores on clips also used for calibration as in-sample references.
- **Global scale.** Set every $s_i$ to a common positive constant $c$. Sweep multiple constants including the preliminary $c=2.0$. Real-audio comparisons of constants are diagnostic.

**Transform and range.** Extending a linear quantizer from $\pm s_i$ to $\pm 3s_i$ reduces clipping, but triples the spacing of its reconstruction levels. Softsign places more levels near zero. Compare linear clamping, softsign and internally bounded tanh at matched range $\pm r s_i$. Let $x=z_i/s_i$, $b=r/(1+r)$ and $a=\operatorname{arctanh}(b)/r$. Map each channel to a common normalized coordinate $q$, clip it to $[-1,1]$, then round to one of the same $L$ evenly spaced levels. Let $\hat q=2c_i/(L-1)-1$.

| Transform | Coordinate $q$ before clipping | Reconstructed $\hat z_i/s_i$ |
|---|---|---|
| Linear | $x/r$ | $r\hat q$ |
| Softsign | $x/[b(1+\lvert x\rvert)]$ | $b\hat q/(1-b\lvert\hat q\rvert)$ |
| Bounded tanh | $\tanh(ax)/b$ | $\operatorname{arctanh}(b\hat q)/a$ |

The original linear clamp corresponds to $r=1$. Include the matched comparison at $r=3$ and assess sensitivity across a range of positive $r$ values. Real audio serves two purposes here. It supplies reference estimates of $s_i$ and provides a signal on which to measure reconstruction quality. The ZFSQ procedure itself uses the fixed default $r=3$. If only a narrow range works and its location varies by domain, that finding limits the claim that a new user can dispense with real-audio calibration.

### Audio Language Modeling Evaluation

We will train an audio language model for streaming conversation generation using Qwen3, VibeVoice-AcousticTokenizer and the [Open Yap 1K](https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k) dataset. The model receives two speaker enrollments (short voice samples) and a short conversation summary. It predicts interleaved conversation text and audio.

#### Open Yap data use

The authors confirmed in writing that using same-speaker enrollments for teacher-forced training of a general conversation model is consistent with the [Open Yap agreement](https://theagenticdatacompany.com/open-yap-1k/license). Each enrollment matches the speaker whose contributions appear under the corresponding label. During training we compute loss against the recorded continuation and backpropagate. At validation checkpoints we measure teacher-forced losses. Neither step generates audio.

Never use Open Yap recordings as voice prompts or prior spoken context when generating audio. This applies to evaluation, demos and generation with a released model. Obtain the authors’ written consent before publishing any Open Yap audio, including clips reconstructed through the codec.

#### Conversation format

The following example abbreviates each run of acoustic frames as `[audio]`. Each frame in the run occupies one `<|audio|>` position. Line breaks are for readability.

```text
<|enrollment|> A:<|begin_audio|>[audio]<|end_audio|> B:<|begin_audio|>[audio]<|end_audio|>
<|summary|> Speaker A and Speaker B, close friends living in Latin America, catch up on recent turmoil in their lives.<|end_header|>
B: Hello.<|begin_audio|>[audio]<|end_audio|>
A: Hi there!<|begin_audio|>[audio]<|end_audio|>
A: How are you?<|begin_audio|>[audio]<|end_audio|>
B: Good!<|begin_audio|>[audio]<|end_audio|>
```

Open Yap 1K provides word-level timestamped transcripts for each speaker, along with isolated long-form speaker tracks of identical duration and sampling rate. For this task we'll combine the tracks into a single mono track and interleave text and audio at sentence boundaries.

Sentence starts determine the audio boundaries.

* Each `<|begin_audio|>` corresponds to the start of the first word in a sentence from speaker A or B.
* Each `<|end_audio|>` corresponds to the start of the first word in the subsequent sentence from either speaker. The last segment extends to the end of the source conversation.

Align each shared boundary once to the continuous 7.5 Hz frame timeline. Thus silence between utterances is included in the audio segments, and overlapping speech is captured exactly once. Consider the following interruption.

```text
[00:10:00.033 - 00:10:05.643] A: I didn't go because, you know, it isn't what it used to be.
[00:10:03.335 - 00:10:04.001] B: Yeah.
[00:10:08.043 - 00:10:14.434] ...
```

The interleaved sequence places B's text at the onset of the interjection, before A has finished speaking:

```text
A: I didn't go because, you know, it isn't what it used to be.
<|begin_audio|>[A only, 00:10:00.033 - 00:10:03.335]<|end_audio|>
B: Yeah.
<|begin_audio|>[A and B overlap, then A alone, then silence, 00:10:03.335 - 00:10:08.043]<|end_audio|>
A: ...
```

The second segment contains the end of A's sentence and about 2.4 seconds of silence after it. The label B identifies the speaker whose sentence starts at this boundary. Both voices can be audible in the ensuing audio.

In the case where multiple sentences start at the same frame boundary after rounding, they all
share the same audio segment. Speaker labels should be written in chronological order by their onset with a space between them. For example, suppose two sentences begin at onsets 1.010 s and 1.030 s and both round to frame 8.

```text
[00:00:01.010 - 00:00:01.562] B: Yeah.
[00:00:01.030 - 00:00:01.493] A: Uh-huh.
```

The resulting serialization is:

```text
B: Yeah. A: Uh-huh.<|begin_audio|>[audio]<|end_audio|>
```

This also applies when multiple sentences from the same speaker begin at the same frame boundary, although this may be the result of transcription or alignment error in the source data.

```text
[00:00:02.010 - 00:00:02.436] A: No.
[00:00:02.060 - 00:00:02.493] A: No.
```

```text
A: No. A: No.<|begin_audio|>[audio]<|end_audio|>
```

**Training and validation windows**

Split by source conversation before windowing. Build the interleaved stream over the recording's frames, then take windows of **4,500 body frames (10 minutes)** with a stride of **3,600 frames (8 minutes)**. Consecutive full windows overlap by **900 frames (2 minutes)**. Enrollment audio, text and control tokens do not count toward the frame quota. Give each window its own header with the original conversation summary unchanged. Use one window per sequence without packing.

* Keep all labeled sentences at a shared start together in each window containing that frame.
* Keep the exact frame boundaries even when a cut falls within a sentence. If the window starts partway through an audio segment, retain the remaining frames in the window without repeating the preceding text or `<|begin_audio|>`. If the window ends inside a segment, stop at the last included frame without adding `<|end_audio|>`. Retain a genuine end marker when the segment ends exactly at the cut.
* Use the first labeled sentence that starts in the window to locate the first supervised token under Section 3. Record the start of its speaker label during serialization. For example, if a window begins with the tail of A’s audio followed by `<|end_audio|>` and B’s next sentence, the first token of B’s label is the first target. A window with no speaker label after the header has no supervised targets.
* Apply the same rule independently in every window. An eligible target in the overlap contributes in both windows, each time with its own preceding context. Retain a shorter final window if it contributes new targets. Stop as soon as a window reaches the end of the source.

**Inference procedure**

1. Pair two authorized voice enrollments from another corpus with a held-out Open Yap text summary. End the prompt with `<|end_header|>` and generate the conversation from scratch.
2. Generate continuously until at least five minutes of audio have been produced (2,250 acoustic frames at 7.5 Hz). Count only generated acoustic frames toward this target. Finish the current audio segment and stop at its `<|end_audio|>` marker before generating another sentence.
3. During generation, continuously decode each acoustic frame through `VibeVoice-AcousticTokenizer` using its *streaming cache*. Preserve the cache across intervening text and append each frame's decoded waveform (3,200 samples at 24 kHz, about 0.133 seconds) in order.
4. Concatenate the waveform segments to form the complete recording, without overlap-add or crossfading.

The model emits all the labeled text for a segment before its audio. Ending at a segment boundary gives it the opportunity to finish speaking the final sentences. Retain the completed segment in the text and audio used for evaluation.

This task is simple to formulate but complex to learn. The model must jointly predict conversational content and generate coherent audio with natural prosodic timing in the style of the enrolled speakers. Interruptions require it to continue one speaker's utterance even as another speaker enters. This makes the task a useful test of ZFSQ in a multimodal language modeling setting.

**Future extension for long conversations.** Beyond these experiments, generation could follow the same 10-minute window and 8-minute stride. At 10 minutes, keep the enrollments, update the summary and evict the oldest 8 minutes of the interleaved body. Reuse the unchanged enrollment cache and recompute from `<|summary|>` through the retained 2 minutes before resuming. The five-minute evaluation uses the full generated prefix. Runtime context compaction, incremental training summaries and training the model to summarize prior turns are outside this study.

#### Baselines

We will compare three systems that advance the acoustic timeline by one frame per LM forward pass.

| ID | System | Quantizer / Bottleneck | Audio Input & Output Head | Per-Frame Step Cost |
| :--- | :--- | :--- | :--- | :---: |
| **M1** | **Proposed Training-Free Softsign SQ + LM** | Pink-noise calibrated softsign ($r=3$, $\alpha=0.75$, $L=25$) on the native 64D latents. No trained codec parameters. | `Linear(64, d_model)` folded into `embed_tokens` at inference. Flat LM head with 1,600 added acoustic rows arranged as 64 blocks of 25. | One LM pass and parallel categorical sampling |
| **M2** | **Trained GFSQ + LM** | Learned `Linear(64, 32)` down-projection, eight FSQ groups with levels $[8,7,6,6]$ ($K_g=2{,}016$), learned `Linear(32, 64)` up-projection. | `Linear(32, d_model)` folded into `embed_tokens` at inference. Flat LM head with 16,128 added acoustic rows arranged as eight blocks of 2,016. | One LM pass and parallel categorical sampling |
| **M3** | **Continuous CALM Head + LM** | Continuous 64D VibeVoice latents with no quantization. | `Linear(64, d_model)` input and a one-step conditional sampler operating on the LM hidden state and Gaussian noise. | One LM pass and one sampler evaluation |

All three systems share the following training conditions.

* Start from the **same pretrained Qwen3 LM weights**.
* Start from the **same pretrained `VibeVoice-AcousticTokenizer` weights**. M2 optionally fine-tunes the decoder. M1 and M3 keep it frozen.
* Train on the **same training and validation split of Open Yap 1K** with the same sequence format and control rules.
* Use the **same optimizer and learning-rate schedule** and train the LM for **two full epochs**.

All three systems project the audio representation into the LM input space using one linear layer.

* **M1.** Native 64D latent $\rightarrow$ ZFSQ softsign quantization and dequantization $\rightarrow$ linear projection to the LM input space.
* **M2.** Native 64D latent $\rightarrow$ learned down-projection to $\mathbb R^{32}$ $\rightarrow$ tanh-bounded GFSQ $\rightarrow$ linear projection of the 32 quantized coordinates to the LM input space.
* **M3.** Continuous 64D latent $\rightarrow$ centering and normalization $\rightarrow$ linear projection to the LM input space.

Both M1 and M2 fold the training-time input projector into their embedding layers for inference. At inference, sample each M2 group independently with temperature and top-p as for M1 channels. All three systems use temperature and top-p for text-mode choices, including `<|begin_audio|>`. Only the binary continue/stop decision is greedy.

* **M1.** Sum 64 rows to recover the projection of the dequantized vector in $\mathbb R^{64}$ as described in Section 3.
* **M2.** Sum eight rows to recover the projection of the grouped vector in $\mathbb R^{32}$. Each row stores the contribution of the four coordinates in that group plus one eighth of the projection bias. The acoustic row stride is 2,016.

**M2 bottleneck training.** Pretrain the GFSQ bottleneck to convergence on the training split. The learned 32-to-64 up-projection supplies the codec decoder. State the decoder policy for each reported M2 result and distinguish any optional variant from the main comparison.

**M3 sampling head.** Adapt the one-step text-to-speech sampler from [Continuous Audio Language Models](https://arxiv.org/pdf/2509.06926) (Appendix A, Tables 10 and 14) to Qwen3 conditioning and 64-dimensional VibeVoice latents. Estimate per-channel means and standard deviations once from unique, valid training conversation frames before windowing. Exclude enrollment copies and validation data. Center and normalize continuous latents for modeling, reversing normalization before codec decoding. Use a six-layer, width-512 MLP with SiLU gating. Train the head from scratch with flow matching on 75% of the batch and Lagrangian Self-Distillation (LSD) on the remaining 25%. Sample a complete frame from Gaussian noise conditioned on the hidden state in one head evaluation. Omit classifier-free guidance, a separate teacher–student backbone distillation stage and any auxiliary acoustic transformer.

**M1 ordinal weight.** Use $\lambda_{\mathrm{ord}}=0.5$ for the main two-epoch run. If the compute budget permits, run a short sweep over $\lambda_{\mathrm{ord}}\in\{0,\tfrac14,\tfrac12,1\}$ at matched training exposure. Zero gives the categorical CE baseline. Use the corresponding early checkpoints of the main run for $0.5$ and train the other settings separately. Report any shortened runs separately from the main comparison.

**Interpreting the comparison.** M1 versus M2 asks whether the training-free quantizer is competitive with a learned grouped bottleneck. M1 versus M3 asks what is gained or lost by discretizing a continuous codec for categorical prediction. These are comparisons of complete systems. M1 and M2 differ in latent dimension, grouping, capacity and codec adaptation. A gap between them cannot be attributed to channel independence alone.

#### Evaluation Protocol & Required Metrics

##### Training Metrics

Evaluate all three models on the held-out validation set at regular checkpoints, including the ends of **Epoch 1** and **Epoch 2**. Log stepwise training losses and plot the validation curves against global training step. Report text CE and binary continue/stop CE separately for all three systems. For the acoustic objective, log per-channel CE and normalized CRPS for M1, per-group CE for M2, and the flow-matching and LSD losses for M3.

**Convergence rate.** A 25-way channel and a 2,016-way group have different prediction problems even before the model sees any context. To compare M1 and M2, measure what fraction of a context-free predictor's log loss each model saves as training proceeds.

For M1 and M2, plot **relative information gain (RIG)** against global training step at every validation point. Estimate one unconditional distribution per channel or group before slicing into overlapping windows. Count each valid training conversation frame once by source and frame index, excluding enrollment copies. For M2, compute the indices with the frozen bottleneck. If a validation level was unseen during training, document a fixed smoothing rule for finite reference log losses. Score the fixed distributions and the model on exactly the same supervised validation frame occurrences, including eligible occurrences in overlapping windows. For $G=64$ (M1) or $G=8$ (M2), use

$$
\mathrm{RIG}(t)=1-
\frac{\sum_{g=1}^{G}\mathrm{CE}_{\mathrm{model},g}(t)}
     {\sum_{g=1}^{G}\mathrm{CE}_{\mathrm{unconditional},g}}.
$$

Both sums use ordinary categorical CE only, excluding CRPS and control losses. The denominator stays fixed for each representation. Match training exposure per step when interpreting slope and saturation. Zero means parity with the unconditional predictor. RIG measures contextual predictability relative to each representation's own baseline. M3 has no discrete acoustic RIG.

Retain mean CE per head and the sum of per-head CEs divided by $\ln 2$ as descriptive bits per frame when CE is measured in nats. The nominal capacities are $64\log_2 25\approx297.2$ bits per frame for M1 and $8\log_2 2016\approx87.8$ for M2. Raw acoustic CE and bits per frame cannot rank audio quality across these representations.

##### Inference Metrics

For a fixed recording, the unquantized codec provides a natural reconstruction reference. For a new conversation, two equally appropriate deliveries of the same sentence can differ in pitch, timing and emphasis. Comparing a sampled frame to a single recorded continuation would penalize some of that variation. We therefore reserve reconstruction measures for quantizer validation and evaluate the language models on free-running generations.

Sample 100 conversations from each system using the same randomly selected enrollment pairs and summaries. Apply the five-minute target and segment completion rule above. Use the same scoring models and normalization rules across all systems.

Use a mono 16 kHz copy of each generated recording for [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization), speaker verification, naturalness scoring and ASR. Preserve the original 24 kHz waveform. Retain simultaneous speaker activity when diarizing, then identify maximal contiguous spans with exactly one active speaker, splitting whenever the speaker changes. Use these spans differently for the first two metrics.

1. **Enrollment Speaker Similarity**

   * For each diarized speaker, concatenate all single-speaker spans in chronological order. Retain tracks with at least one second of speech and a finite, nonzero embedding. Keep each original enrollment separate and resample it to mono 16 kHz.
   * Apply the same [ReDimNet2](https://github.com/PalabraAI/redimnet2) B6 large-margin checkpoint (`vb2+vox2_v0`) to each track and enrollment. Divide $T$ seconds into $\lceil T/6\rceil$ nonoverlapping chunks of nearly equal sample count, retaining all samples. A 10-second enrollment yields two 5-second chunks. L2-normalize each embedding, take their arithmetic mean and L2-normalize the result. This gives one vector per track or enrollment.
   * For exactly two usable tracks $S_1,S_2$ and enrollments $E_1,E_2$, compute all four cosine similarities $C_{ij}=\operatorname{sim}(S_i,E_j)$.
   * Assign the pair with the highest individual score first. Assign the remaining speaker to the remaining enrollment. For example, if $C_{12}$ wins, the scores for that conversation are $C_{12}$ and $C_{21}$. This greedy assignment can differ from the permutation with the highest total score.
   * Report the mean and population standard deviation over both assigned scores across conversations. Record cases without exactly two usable speaker tracks so speaker collapse remains visible. Do not force two speakers or select the best two from a larger set.

2. **Predicted Speech Naturalness ([UTMOSv2](https://github.com/sarulab-speech/UTMOSv2))**

   * Use the original, contiguous single-speaker spans. Exclude spans of 3 seconds or less. Score each remaining span up to and including 10 seconds intact. Divide a longer span of $T$ seconds into $\lceil T/10\rceil$ nonoverlapping segments of nearly equal sample count. Keep every sample once. For example, 11 seconds gives two 5.5-second segments and 30 seconds gives three 10-second segments.
   * Use `fusion_stage3` with the `sarulab` domain and `remove_silent_section=False`. Follow the [inference protocol](https://github.com/sarulab-speech/UTMOSv2/blob/main/docs/inference.md) with five repetitions for each of five folds. Fix the sampling seeds across systems. Average the 25 predictions to obtain one score per segment.
   * Report the mean and population standard deviation over scored segments, weighting each segment equally. Report the number of scored segments and failures separately. Compute coverage before splitting. Pool the counts and durations across recordings for each system and report the fractions of single-speaker spans and single-speaker duration retained. Mark coverage undefined for an empty denominator.
   * This score estimates naturalness only for eligible speech from one speaker at a time. It excludes overlap and short utterances such as backchannels. Random crops can overlap or miss parts of a segment, so eligibility coverage does not measure the exact audio sampled by the model.

3. **Linguistic Coherence (LM Perplexity)**

   Remove the prompt, audio payloads and audio control markers from the generated sequence. Preserve speaker turns. Feed the generated text directly into a fixed external language model to compute perplexity. Report the mean and standard deviation across conversations. This measures the predictability of the generated dialogue and can reward repetition.

4. **Speech–Text Consistency (Word Error Rate)**

   Transcribe the full generated mono recording with [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) in verbatim mode (`transcript_mode="verbatim"`). Use the text generated by the audio LM as the reference. Strip speaker labels and control markers and apply identical text normalization to the reference and ASR hypothesis. Neither linguistic measure uses diarization timings or utterance cuts.

   Accumulate substitutions $S$, deletions $D$, insertions $I$ and reference word counts $N_{\mathrm{ref}}$ across recordings and report corpus word error rate.

   $$
   \mathrm{WER}=\frac{\sum S+\sum D+\sum I}{\sum N_{\mathrm{ref}}}.
   $$

   Perplexity asks whether the dialogue text is plausible. WER asks whether the model spoke the words it generated. ASR mistakes and word-order differences during overlapping speech can raise WER even when the intended words are audible.

5. **Throughput (Audio Frames per Second & Real-Time Factor)**

   Measure end-to-end autoregressive generation throughput in audio frames per second and wall-clock real-time factor (elapsed seconds divided by actual generated audio seconds). Include text generation, control decisions, acoustic sampling and VibeVoice decoding. Use batch sizes 1 and 16 in `bfloat16` on identical GPU hardware. Report the mean and standard deviation for each system and state the batch aggregation convention.

6. **Model Size (Parameter Breakdown)**

   Report exact parameter counts for the codec, quantizer or bottleneck, input embeddings and projectors, transformer backbone and output head (including any continuous sampler). Distinguish frozen and trainable parameters, count shared weights once, account for any untying of the input and output weights, and report the **total deployable parameter count** after folding.
