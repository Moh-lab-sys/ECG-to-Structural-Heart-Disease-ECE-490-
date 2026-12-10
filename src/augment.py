"""ECG-specific data augmentation, applied to the training split only.

Applied to one ECG of shape (2500, 12) before the 1D/2D reshape, so the same function serves both
architectures. Each transform fires independently with probability ``p``.
"""

import numpy as np


def augment(x, p=0.5, rng=None):
    """Return an augmented copy of one ECG ``x`` (time, leads)."""
    rng = rng or np.random
    x = x.copy()
    if rng.rand() < p:                                        # amplitude scaling, per lead
        x *= rng.uniform(0.8, 1.2, size=(1, x.shape[1])).astype(x.dtype)
    if rng.rand() < p:                                        # additive Gaussian noise
        x += rng.normal(0, 0.01 * x.std(), size=x.shape).astype(x.dtype)
    if rng.rand() < p:                                        # circular time shift
        x = np.roll(x, rng.randint(-100, 100), axis=0)
    if rng.rand() < p:                                        # lead dropout (a noisy/disconnected lead)
        x[:, rng.randint(x.shape[1])] = 0.
    if rng.rand() < p:                                        # contiguous time mask
        s = rng.randint(0, x.shape[0] - 200)
        x[s:s + 200] = 0.
    return x
