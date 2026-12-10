"""CNNs on the raw 12-lead ECG used in the CNN architecture sweep.

Two families, both ending in four sigmoid logits (one per label):

- ``build_cnn_1d``: depthwise-separable 1D CNN. Every block first filters each
  input channel on its own (a depthwise convolution, ``groups`` = channels, with
  ``mult`` filters per channel), then a 1x1 pointwise convolution mixes the
  channels. In the first block the channels are the 12 leads, so each lead gets
  ``mult`` private temporal filters before any cross-lead mixing is learned.
  ``mult=1`` was too narrow and under-fit; ``mult=4`` is the setting used.
- ``build_cnn_2d``: the (12, 2500) signal as a one-channel image, 3x7 kernels,
  pooling over time first and then over time and leads.

Input layouts: 1D takes (batch, 12, 2500); 2D takes (batch, 1, 12, 2500).
Models are returned on the CPU; the caller moves them to a device.
"""

import torch.nn as nn

N_LABELS = 4


def build_cnn_1d(mult=4, widths=(32, 64, 128, 128), n_leads=12, n_labels=N_LABELS, dropout=0.3):
    layers, c_in = [], n_leads
    for c_out in widths:
        layers += [
            nn.Conv1d(c_in, c_in * mult, 7, padding=3, groups=c_in),   # depthwise: no mixing across channels
            nn.BatchNorm1d(c_in * mult), nn.ReLU(),
            nn.Conv1d(c_in * mult, c_out, 1),                          # pointwise: mixes channels
            nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2),
        ]
        c_in = c_out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
                         nn.Linear(c_in, n_labels))


def build_cnn_2d(n_labels=N_LABELS, dropout=0.3):
    def block(c_in, c_out, pool):
        return [nn.Conv2d(c_in, c_out, (3, 7), padding=(1, 3)), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(pool)]
    return nn.Sequential(*block(1, 16, (1, 2)), *block(16, 32, (1, 2)), *block(32, 64, (2, 2)), *block(64, 128, (2, 2)),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, n_labels))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
