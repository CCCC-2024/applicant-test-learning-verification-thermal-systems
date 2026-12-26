"""Task 2: fit the unconstrained and constrained residual models and select their size.

Both models use the same piecewise-linear basis on a uniform knot grid over the training
range of x1. The number of knots is the only hyperparameter; it is selected per model by
the full-rollout RMSE on the validation split. The data are noise-free, so that error keeps
falling as knots are added, even once some segments hold too few training samples to pin
down their slope; such knot counts are excluded. The test splits are not touched here.
"""
import numpy as np

from thermal.files import load
from thermal.learning import MODELS, fit, residual, save_models, scores

KNOT_COUNTS = (5, 9, 17, 33, 65, 129)
MIN_SAMPLES = 5  # training samples of x1 required in every segment


def main():
    t, x, w = load("training")
    t_val, x_val, w_val = load("validation")
    x1_range = x[..., 0].min(), x[..., 0].max()

    selected = {}
    for name, constrained in MODELS.items():
        print(f"\n{name}\n knots   one-step RMSE (x1, x2)   rollout RMSE (x1, x2)")
        best = np.inf
        for n in KNOT_COUNTS:
            knots = np.linspace(*x1_range, n)
            if np.histogram(x[:, :-1, 0], knots)[0].min() < MIN_SAMPLES:
                print(f" {n:5d}   excluded: a segment holds fewer than {MIN_SAMPLES} training samples")
                continue
            theta = fit(knots, t, x, w, constrained)
            step_err, roll_err = scores(residual(theta, knots, constrained), t_val, x_val, w_val)
            print(f" {n:5d}   {step_err[0]:.2e}  {step_err[1]:.2e}      {roll_err[0]:.2e}  {roll_err[1]:.2e}")
            if roll_err.sum() < best:
                best, selected[name] = roll_err.sum(), (theta, knots)
        print(f" selected: {len(selected[name][1])} knots")
    save_models(selected)


if __name__ == "__main__":
    main()
