"""Piecewise-linear residual models, fitted to one-step predictions of sampled trajectories.

Sample times are assumed uniform, as in the supplied datasets.
"""
from functools import partial

import numpy as np
from scipy.optimize import least_squares

from thermal.dynamics import F_LIP, F_RANGE, open_loop
from thermal.files import RESULTS
from thermal.integrators import simulate

MODELS = {"unconstrained": False, "constrained": True}  # name -> constrained
MODELS_PATH = RESULTS / "models.npz"


def pwl(theta, knots, x, clamp=None):
    """Continuous piecewise-linear function of x; theta = (value at knots[0], slope per segment).

    The end segments extend linearly beyond the knots; clamp = (lo, hi) clips the output.
    """
    slopes = theta[1:]
    values = theta[0] + np.concatenate(([0.0], np.cumsum(slopes * np.diff(knots))))
    i = np.clip(np.searchsorted(knots, x) - 1, 0, len(slopes) - 1)
    y = values[i] + slopes[i] * (x - knots[i])
    return y if clamp is None else np.clip(y, *clamp)


def residual(theta, knots, constrained):
    """Residual model f(x1). The constrained one is clipped to the certified range."""
    return partial(pwl, theta, knots, clamp=F_RANGE if constrained else None)


def one_step(f, t, x, w, substeps=1):
    """Predict x[:, k+1] from the observed x[:, k], for every trajectory and every k."""
    return simulate(open_loop(f, w[:, :, None]), x[:, :-1], t[:2], substeps=substeps)[..., 1, :]


def rollout(f, t, x, w, substeps=1):
    """Predict the whole trajectory from the observed initial state only."""
    return simulate(open_loop(f, w), x[:, 0], t, substeps=substeps)


def rmse(pred, x):
    """Per-state RMSE over trajectories and time."""
    return np.sqrt(((pred - x) ** 2).mean(axis=(0, 1)))


def scores(f, t, x, w):
    """Per-state RMSE of the one-step predictions and of the full rollouts."""
    return rmse(one_step(f, t, x, w), x[:, 1:]), rmse(rollout(f, t, x, w), x)


def fit(knots, t, x, w, constrained):
    """Least-squares fit of the pwl parameters to the one-step prediction error.

    Constrained: slopes are boxed to [0, F_LIP], so every feasible theta gives a nondecreasing,
    F_LIP-Lipschitz function, and the clamp in `residual` gives the range.
    """
    def errors(theta):
        return (one_step(residual(theta, knots, constrained), t, x, w) - x[:, 1:]).ravel()

    n_slopes = len(knots) - 1
    theta0 = np.r_[np.mean(F_RANGE), np.full(n_slopes, F_LIP / 2)]  # centre of the constrained box
    bounds = (np.r_[F_RANGE[0], np.zeros(n_slopes)], np.r_[F_RANGE[1], np.full(n_slopes, F_LIP)])
    # Noise-free data make the errors tiny, so the default tolerances would stop too early.
    return least_squares(errors, theta0, bounds=bounds if constrained else (-np.inf, np.inf),
                         xtol=1e-12, ftol=1e-12, gtol=1e-12).x


def save_models(parameters):
    """parameters: {name: (theta, knots)} for the names in MODELS."""
    RESULTS.mkdir(exist_ok=True)
    arrays = {}
    for name, (theta, knots) in parameters.items():
        arrays[f"{name}_theta"], arrays[f"{name}_knots"] = theta, knots
    np.savez(MODELS_PATH, **arrays)


def load_models():
    """The selected residual models as callables, keyed by name."""
    saved = np.load(MODELS_PATH)
    return {name: residual(saved[f"{name}_theta"], saved[f"{name}_knots"], constrained)
            for name, constrained in MODELS.items()}
