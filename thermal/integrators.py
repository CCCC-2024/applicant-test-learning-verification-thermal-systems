"""Fixed-step explicit integrators, restarted on every sample interval."""
from functools import partial

import numpy as np


def euler_step(F, x, h):
    return x + h * F(x)


def rk4_step(F, x, h):
    k1 = F(x)
    k2 = F(x + 0.5 * h * k1)
    k3 = F(x + 0.5 * h * k2)
    k4 = F(x + h * k3)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(rhs, x0, t, step=rk4_step, substeps=1):
    """Integrate from x0 (..., 2) over sample times t (K+1,).

    rhs(x, k) is the vector field on [t[k], t[k+1]). Each interval is split into
    `substeps` equal steps, so no step straddles an input change.
    Returns states at t, shape (..., K+1, 2).
    """
    xs = [x0]
    x = x0
    for k in range(len(t) - 1):
        F = partial(rhs, k=k)
        h = (t[k + 1] - t[k]) / substeps
        for _ in range(substeps):
            x = step(F, x, h)
        xs.append(x)
    return np.stack(xs, axis=-2)
