import torch
import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path
from transformers import AutoFeatureExtractor, VibeVoiceAcousticTokenizerModel
from transformers.audio_utils import load_audio


def compute_si_sdr(estimate: torch.Tensor, reference: torch.Tensor, eps: float = 1e-8) -> float:
    min_len = min(estimate.shape[-1], reference.shape[-1])
    est = estimate[..., :min_len].float()
    ref = reference[..., :min_len].float()

    est = est - est.mean(dim=-1, keepdim=True)
    ref = ref - ref.mean(dim=-1, keepdim=True)

    alpha = torch.sum(est * ref, dim=-1, keepdim=True) / (torch.sum(ref ** 2, dim=-1, keepdim=True) + eps)
    s_target = alpha * ref
    e_noise = est - s_target

    si_sdr = 10.0 * torch.log10(
        (torch.sum(s_target ** 2, dim=-1) + eps) / (torch.sum(e_noise ** 2, dim=-1) + eps)
    )
    return si_sdr.mean().item()


class PerChannelQuantizer(torch.nn.Module):
    def __init__(self, num_channels: int = 64):
        super().__init__()
        self.num_channels = num_channels
        self.register_buffer("scales", torch.ones(num_channels))

    @torch.no_grad()
    def calibrate_from_latents(self, latents_list: list[torch.Tensor], percentile: float = 0.999):
        flat = torch.cat(
            [self._to_channels_last(z).reshape(-1, self.num_channels) for z in latents_list],
            dim=0,
        )
        scales = torch.quantile(flat.abs().float(), percentile, dim=0)
        self.scales.copy_(scales.clamp(min=1e-5))

    @torch.no_grad()
    def calibrate_from_pink_noise(
        self,
        model: VibeVoiceAcousticTokenizerModel,
        sr: int = 24000,
        duration_sec: float = 30.0,
        percentile: float = 0.999,
        target_rms: float = 0.08,
    ):
        n_samples = int(sr * duration_sec)
        n_samples = ((n_samples + 3199) // 3200) * 3200

        white = torch.randn(1, 1, n_samples, device=model.device, dtype=torch.float32)
        freqs = torch.fft.rfftfreq(n_samples, d=1.0 / sr, device=model.device)
        pink_filter = 1.0 / torch.sqrt(freqs.clamp(min=80.0))
        pink = torch.fft.irfft(torch.fft.rfft(white) * pink_filter, n=n_samples)
        pink = pink * (target_rms / (pink.std() + 1e-8))

        enc = model.encode(pink.to(model.dtype), sample=False)
        flat = self._to_channels_last(enc.latents).reshape(-1, self.num_channels)
        scales = torch.quantile(flat.abs().float(), percentile, dim=0)
        self.scales.copy_(scales.clamp(min=1e-5))

    def quantize_linear(self, z: torch.Tensor, num_levels: int) -> torch.Tensor:
        z_cl, transposed = self._to_channels_last(z, return_flag=True)
        s = self.scales.to(device=z_cl.device, dtype=z_cl.dtype)

        z_clamped = torch.clamp(z_cl, -s, s)
        norm = (z_clamped + s) / (2.0 * s)
        indices = torch.round(norm * (num_levels - 1))
        z_hat = ((indices / (num_levels - 1)) * 2.0 - 1.0) * s
        return z_hat.transpose(1, 2) if transposed else z_hat

    def quantize_softsign(self, z: torch.Tensor, num_levels: int, alpha: float = 0.80) -> torch.Tensor:
        z_cl, transposed = self._to_channels_last(z, return_flag=True)
        s = self.scales.to(device=z_cl.device, dtype=z_cl.dtype)

        y = z_cl / (s + z_cl.abs())
        y_clamped = torch.clamp(y, -alpha, alpha)
        norm = (y_clamped + alpha) / (2.0 * alpha)
        indices = torch.round(norm * (num_levels - 1))
        y_hat = ((indices / (num_levels - 1)) * 2.0 - 1.0) * alpha

        z_hat = (s * y_hat) / (1.0 - y_hat.abs())
        return z_hat.transpose(1, 2) if transposed else z_hat

    def _to_channels_last(self, x: torch.Tensor, return_flag: bool = False):
        if x.shape[-1] == self.num_channels:
            return (x, False) if return_flag else x
        if x.ndim == 3 and x.shape[1] == self.num_channels:
            return (x.transpose(1, 2), True) if return_flag else x.transpose(1, 2)
        raise ValueError(f"Expected channel dim {self.num_channels}, got {x.shape}")


def run_sweep(
    model: VibeVoiceAcousticTokenizerModel,
    quantize_fn,
    cached_items: list[dict],
    L_values: list[int],
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    print(f"\n=== Running Sweep: {label} ===")
    mean_sisdri = []
    std_sisdri = []

    for L in L_values:
        start = time.perf_counter()
        scores = []
        with torch.no_grad():
            for item in cached_items:
                z_hat = quantize_fn(item["latents"], num_levels=L)
                recon_quant = model.decode(latents=z_hat).audio.squeeze().cpu()
                quant_sisdr = compute_si_sdr(recon_quant, item["orig"])
                scores.append(quant_sisdr - item["baseline_sisdr"])

        mean_sisdri.append(np.mean(scores))
        std_sisdri.append(np.std(scores))
        end = time.perf_counter()
        if L in {3, 4, 6, 8, 12, 15, 17, 24, 32, 64}:
            print(f"L = {L:2d} | SI-SDRi: {mean_sisdri[-1]:+6.2f} dB (±{std_sisdri[-1]:.2f}) | Time: {end - start:.2f}s")

    return np.array(mean_sisdri), np.array(std_sisdri)


# --- Setup ---
model_id = "microsoft/VibeVoice-AcousticTokenizer"
L_values = list(range(3, 65))
alphas = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9]

base_dir = Path(__file__).resolve().parent
input_dir = base_dir / "audios"

feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)
model = VibeVoiceAcousticTokenizerModel.from_pretrained(model_id, device_map="auto").eval()
sr = feature_extractor.sampling_rate

wav_paths = sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".wav")
quantizer = PerChannelQuantizer(num_channels=64).to(model.device)

# --- Pass 1: Encode originals & compute unquantized baseline SI-SDR ---
cached_items = []
for audio_path in wav_paths:
    orig_wav = load_audio(str(audio_path), sampling_rate=sr)
    inputs = feature_extractor(orig_wav, sampling_rate=sr, pad_to_multiple_of=3200).to(
        model.device, model.dtype
    )

    with torch.no_grad():
        enc = model.encode(inputs.input_values, sample=False)
        recon_no_quant = model.decode(latents=enc.latents).audio.squeeze().cpu()

    orig_tensor = torch.tensor(orig_wav, dtype=torch.float32)
    baseline_sisdr = compute_si_sdr(recon_no_quant, orig_tensor)

    cached_items.append({
        "latents": enc.latents,
        "orig": orig_tensor,
        "baseline_sisdr": baseline_sisdr,
    })

# --- Sweep 1: Linear + Real Audio Calibration ---
quantizer.calibrate_from_latents([item["latents"] for item in cached_items], percentile=0.999)
mean_lin_real, _ = run_sweep(
    model, quantizer.quantize_linear, cached_items, L_values, "Linear + Real Audio Calibration"
)

# --- Sweep 2..6: Softsign (various alphas) + Pink Noise Calibration ---
quantizer.calibrate_from_pink_noise(model, sr=sr, duration_sec=30.0, percentile=0.999)
softsign_results = {}
for alpha in alphas:
    mean_soft, _ = run_sweep(
        model,
        lambda z, num_levels, a=alpha: quantizer.quantize_softsign(z, num_levels=num_levels, alpha=a),
        cached_items,
        L_values,
        f"Softsign (alpha={alpha}) + Pink Noise Calibration",
    )
    softsign_results[alpha] = mean_soft

# --- Thin-Line Overlay Plot ---
plt.figure(figsize=(11, 6))

plt.plot(
    L_values,
    mean_lin_real,
    "-o",
    markersize=2.5,
    linewidth=1.3,
    color="black",
    zorder=10,
    label="Linear + Real Audio (Reference)",
)

palette = ["tab:purple", "tab:blue", "tab:cyan", "tab:orange", "tab:red", "tab:green", "tab:brown", "tab:pink", "tab:gray"]
for alpha, color in zip(alphas, palette):
    max_reach = alpha / (1.0 - alpha)
    plt.plot(
        L_values,
        softsign_results[alpha],
        "-",
        linewidth=1.05,
        color=color,
        label=f"Softsign α={alpha:.2f} (max={max_reach:.1f}s) + Pink Noise",
    )

plt.axhline(0.0, color="gray", linestyle="--", linewidth=0.9, label="Unquantized Baseline (0.0 dB)")
plt.axvline(8, color="crimson", linestyle=":", linewidth=1.0, alpha=0.8, label="Perceptual Knee (L = 8)")
plt.axvline(25, color="seagreen", linestyle=":", linewidth=1.0, alpha=0.8, label="Target Operating Point (L = 25)")

plt.xscale("log", base=2)
tick_L = [3, 4, 5, 6, 7, 8, 10, 12, 15, 17, 24, 32, 48, 64]
plt.xticks(tick_L, [str(l) for l in tick_L])
plt.xlabel("Quantization Levels per Channel (L)")
plt.ylabel("SI-SDRi vs. Unquantized (dB)")
plt.title("VibeVoice 64D Quantization: Linear (Real Audio) vs. Softsign α Sweep (Pink Noise)")
plt.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.4)
plt.legend(loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig(base_dir / "sisdri_vs_L_alpha_sweep.png", dpi=180)
plt.show()
