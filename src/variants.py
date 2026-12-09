"""Model variants for the signal-representation experiments (Part A).

Every variant is built so that it takes the same raw input as the main
model, a (batch, 12, 2500) ECG, and returns 4 logits. Any preprocessing
(filtering, dropping leads, the spectrogram) happens inside the model, as
a fixed first step. That has two benefits:

- the training, evaluation and screening code stays exactly the same, so
  every variant is scored under the same protocol as the main model;
- the robustness tests add their noise to the raw ECG, before the
  preprocessing, as noise would arrive in practice. So they show whether a
  filter actually protects the model.

Variants:
- bandpass_05_40: zero-phase 0.5-40 Hz band-pass filter, then the 1D ResNet.
  Does filtering help, or does it only remove useful signal?
- lead_I_only, limb_leads_only, chest_leads_only: the 1D ResNet retrained
  with all other leads set to zero. Lead I alone is what a smartwatch records.
- spectrogram_cnn: each lead becomes a time-frequency image (short-time
  Fourier transform), the 12 images are stacked as channels, and a 2D CNN
  reads them.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from echonext import LEAD_NAMES
from waveform_model import LABELS, ECGResNet

FS = 250  # EchoNext sampling rate (Hz)

LIMB = ["I", "II", "III", "aVR", "aVL", "aVF"]
CHEST = ["V1", "V2", "V3", "V4", "V5", "V6"]

PART_A_CONFIGS = {
    "bandpass_05_40": {"pre": "bandpass"},
    "lead_I_only": {"leads": ["I"]},
    "limb_leads_only": {"leads": LIMB},
    "chest_leads_only": {"leads": CHEST},
    "spectrogram_cnn": {"arch": "spectrogram"},
}


class Bandpass(nn.Module):
    """Zero-phase Butterworth band-pass filter, applied in the frequency domain.

    The gain is the squared Butterworth magnitude, which is what running the
    filter forwards and backwards (scipy's filtfilt) gives, so the waveform is
    not shifted in time. The signal is mirrored at both ends before the FFT to
    avoid edge artefacts. It has no trainable weights, and gradients pass
    through it, so the attacks still work on the raw input.
    """

    def __init__(self, low=0.5, high=40.0, fs=FS, order=4, pad=500):
        super().__init__()
        self.low, self.high, self.fs, self.order, self.pad = low, high, fs, order, pad

    def gain(self, n, device, dtype):
        f = torch.fft.rfftfreq(n, d=1 / self.fs, device=device, dtype=dtype)
        lowpass = 1 / (1 + (f / self.high) ** (2 * self.order))
        highpass = torch.where(f > 0, 1 / (1 + (self.low / f.clamp(min=1e-9)) ** (2 * self.order)),
                               torch.zeros_like(f))
        return lowpass * highpass

    def forward(self, x):
        n = x.shape[-1]
        xp = F.pad(x, (self.pad, self.pad), mode="reflect")
        spec = torch.fft.rfft(xp, dim=-1) * self.gain(xp.shape[-1], x.device, x.dtype)
        return torch.fft.irfft(spec, n=xp.shape[-1], dim=-1)[..., self.pad:self.pad + n]


class LeadMask(nn.Module):
    """Keeps the given leads and sets all others to zero."""

    def __init__(self, leads):
        super().__init__()
        mask = torch.zeros(1, len(LEAD_NAMES), 1)
        mask[0, [LEAD_NAMES.index(l) for l in leads]] = 1
        self.register_buffer("mask", mask)

    def forward(self, x):
        return x * self.mask


class WithInput(nn.Module):
    """A fixed input step (filter or lead mask) followed by a model."""

    def __init__(self, pre, net):
        super().__init__()
        self.pre, self.net = pre, net

    def forward(self, x, tab=None):
        return self.net(self.pre(x), tab)


class SpectrogramCNN(nn.Module):
    """2D CNN on per-lead spectrograms.

    Short-time Fourier transform with a 0.256 s window (64 samples) moved by
    0.064 s (16 samples): each lead becomes a 33-frequency x 157-time image
    of log magnitudes. The 12 images are the input channels of four
    conv-conv-pool blocks, then global average pooling and a linear head.
    About 1.2 million weights, close to the 1D ResNet's 1.0 million.
    """

    def __init__(self, n_leads=12, n_labels=len(LABELS), widths=(32, 64, 128, 256), n_fft=64, hop=16,
                 dropout=0.2):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("window", torch.hann_window(n_fft))
        self.norm = nn.BatchNorm2d(n_leads)
        layers, c = [], n_leads
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2, ceil_mode=True)]
            c = w
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c, n_labels))

    def spectrogram(self, x):
        b, c, t = x.shape
        spec = torch.stft(x.reshape(b * c, t), self.n_fft, hop_length=self.hop, window=self.window,
                          return_complex=True)
        mag = torch.log1p(spec.abs())
        return mag.reshape(b, c, mag.shape[-2], mag.shape[-1])

    def forward(self, x, tab=None):
        if tab is not None:
            raise ValueError("the spectrogram model takes the ECG only")
        return self.head(self.features(self.norm(self.spectrogram(x))))


def build_model(name, n_tabular=0):
    """The model for a configuration name ("name" or "name@NN" for a learning-curve run)."""
    spec = PART_A_CONFIGS.get(name.split("@")[0])
    if spec is None:
        return ECGResNet(n_tabular=n_tabular)
    if n_tabular:
        raise ValueError(f"{name} is a waveform-only variant")
    if spec.get("arch") == "spectrogram":
        return SpectrogramCNN()
    if spec.get("pre") == "bandpass":
        return WithInput(Bandpass(), ECGResNet())
    return WithInput(LeadMask(spec["leads"]), ECGResNet())


if __name__ == "__main__":
    # Shape and behaviour checks on random data (no patient data).
    import numpy as np

    x = torch.randn(4, 12, 2500)
    for name in ["waveform_only", *PART_A_CONFIGS]:
        m = build_model(name)
        out = m(x)
        print(f"{name:18s} output {tuple(out.shape)}  weights {sum(p.numel() for p in m.parameters()):,}")

    # The band-pass keeps a 10 Hz sine, removes a 0.1 Hz drift and 60 Hz mains hum.
    t = torch.arange(2500) / FS
    sig = torch.sin(2 * np.pi * 10 * t)
    dirty = sig + 2 * torch.sin(2 * np.pi * 0.1 * t) + 0.5 * torch.sin(2 * np.pi * 60 * t)
    clean = Bandpass()(dirty.view(1, 1, -1)).view(-1)
    err = (clean - sig)[250:-250].abs().max().item()
    print(f"band-pass: max error vs the pure 10 Hz sine (edges excluded) {err:.3f}")
    assert err < 0.05

    # Lead mask keeps lead I only.
    kept = LeadMask(["I"])(x)
    assert torch.equal(kept[:, 0], x[:, 0]) and kept[:, 1:].abs().sum() == 0
    print("lead mask: ok")
