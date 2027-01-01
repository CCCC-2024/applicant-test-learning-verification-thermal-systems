"""Task 2: fit the unconstrained and constrained residual models and select their size.

Both models use the same piecewise-linear basis on a uniform knot grid over the training
range of x1. The number of knots is the only hyperparameter; it is selected per model by
the full-rollout RMSE on the validation split. The data are noise-free, so that error keeps
falling as knots are added, even once some segments hold too few training samples to pin
down their slope. Every knot count is fitted to show this, but only those with enough
samples in every segment are eligible. The selected models are then used to measure what
the single RK4 step per sample costs. The test splits are not touched here.
"""
import numpy as np

from thermal.files import load
from thermal.learning import MODELS, fit, one_step, residual, rmse, rollout, save_models, scores

KNOT_COUNTS = (5, 9, 17, 33, 65, 129, 257, 513)
MIN_SAMPLES = 5  # training samples of x1 required in every segment (a heuristic)
REFINED = 64  # RK4 substeps per sample that stand in for exact integration of a model


def main():
    t, x, w = load("training")
    t_val, x_val, w_val = load("validation")
    x1_range = x[..., 0].min(), x[..., 0].max()

    selected = {}
    for name, constrained in MODELS.items():
        print(f"\n{name}\n knots   one-step RMSE (x1, x2)   rollout RMSE (x1, x2)   "
              "training samples per segment: fewest, segments with none")
        best = np.inf
        for n in KNOT_COUNTS:
            knots = np.linspace(*x1_range, n)
            counts = np.histogram(x[:, :-1, 0], knots)[0]
            eligible = counts.min() >= MIN_SAMPLES
            theta = fit(knots, t, x, w, constrained)
            step_err, roll_err = scores(residual(theta, knots, constrained), t_val, x_val, w_val)
            print(f" {n:5d}   {step_err[0]:.2e}  {step_err[1]:.2e}      {roll_err[0]:.2e}  {roll_err[1]:.2e}      "
                  f"{counts.min():4d}, {(counts == 0).sum():2d}{'' if eligible else '   not eligible'}")
            if eligible and roll_err.sum() < best:
                best, selected[name] = roll_err.sum(), (theta, knots)
        print(f" selected: {len(selected[name][1])} knots")
    save_models(selected)

    print(f"\ncost of one RK4 step per sample for the selected models: RMSE of x1 between A = one step,\n"
          f"B = {REFINED} substeps and C = the data. Last column: largest difference between B and "
          f"{REFINED // 2} substeps.\n"
          " model           split        prediction   A - B      B - C      A - C      B vs half")
    splits = {"training": (t, x, w), "validation": (t_val, x_val, w_val)}
    for name, constrained in MODELS.items():
        f = residual(*selected[name], constrained)
        for split, (t_s, x_s, w_s) in splits.items():
            for label, predict, target in (("one-step", one_step, x_s[:, 1:]), ("rollout", rollout, x_s)):
                a, half, b = (predict(f, t_s, x_s, w_s, m) for m in (1, REFINED // 2, REFINED))
                print(f" {name:14s}  {split:10s}   {label:8s}     {rmse(a, b)[0]:.2e}   {rmse(b, target)[0]:.2e}   "
                      f"{rmse(a, target)[0]:.2e}   {np.abs(b - half).max():.1e}")


if __name__ == "__main__":
    main()
