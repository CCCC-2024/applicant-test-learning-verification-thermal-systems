"""Task 2: final evaluation of the selected models on the two test splits.

Reports one-step and full-rollout RMSE per state, the physical properties of the learned
residuals on [-5, 5], and figures of the residuals and of representative rollouts.
"""
import matplotlib.pyplot as plt
import numpy as np

from thermal.dynamics import F_LIP, F_RANGE
from thermal.files import load, save_figure
from thermal.learning import load_models, rollout, scores


def report_residuals(models, x1_train):
    """Print the range and slopes of each learned residual on [-5, 5] and plot them."""
    grid = np.linspace(-5, 5, 2001)
    fig, (ax_f, ax_slope) = plt.subplots(1, 2, figsize=(9, 3.4))
    print("\nproperties on [-5, 5]:   min f    max f   min slope   max slope")
    for name, f in models.items():
        values = f(grid)
        slopes = np.diff(values) / np.diff(grid)
        print(f" {name:14s}      {values.min():7.3f}  {values.max():7.3f}  {slopes.min():9.4f}  {slopes.max():10.4f}")
        ax_f.plot(grid, values, label=name)
        ax_slope.plot(grid[:-1], slopes)
    for ax, bounds in ((ax_f, F_RANGE), (ax_slope, (0.0, F_LIP))):
        for bound in bounds:
            ax.axhline(bound, color="k", ls=":", lw=0.8)
        ax.axvspan(x1_train.min(), x1_train.max(), color="0.9", label="training range of $x_1$")
        ax.set_xlabel("$x_1$")
    ax_f.set_ylabel("$f_\\theta(x_1)$")
    ax_slope.set_ylabel("slope of $f_\\theta$")
    ax_f.legend()
    save_figure(fig, "task2_residuals")


def plot_rollouts(models, cases):
    """cases: (title, t, x, w) of single trajectories. Top: x1 rollouts; bottom: their error."""
    fig, axes = plt.subplots(2, len(cases), figsize=(10, 4.6), sharex=True)
    for (ax_x, ax_err), (title, t, x, w) in zip(axes.T, cases):
        ax_x.plot(t, x[0, :, 0], "k", lw=2.5, alpha=0.4, label="data")
        for name, f in models.items():
            pred = rollout(f, t, x, w)
            ax_x.plot(t, pred[0, :, 0], "--", label=name)
            ax_err.semilogy(t[1:], np.abs(pred - x)[0, 1:, 0])
        ax_x.set_title(title)
        ax_err.set_xlabel("time [h]")
    axes[0, 0].set_ylabel("$x_1$ rollout")
    axes[1, 0].set_ylabel("$|x_1$ error$|$")
    axes[0, 0].legend()
    save_figure(fig, "task2_rollouts")


def main():
    models = load_models()
    data = {split: load(split) for split in ("test_interpolation", "test_extrapolation")}

    for split, (t, x, w) in data.items():
        print(f"\n{split}\n model           one-step RMSE (x1, x2)   rollout RMSE (x1, x2)")
        for name, f in models.items():
            step_err, roll_err = scores(f, t, x, w)
            print(f" {name:14s}  {step_err[0]:.2e}  {step_err[1]:.2e}      {roll_err[0]:.2e}  {roll_err[1]:.2e}")

    _, x_train, _ = load("training")
    report_residuals(models, x_train[..., 0])

    t_in, x_in, w_in = data["test_interpolation"]
    t, x, w = data["test_extrapolation"]
    cold, hot = x[:, 0, 0].argmin(), x[:, 0, 0].argmax()
    plot_rollouts(models, [("interpolation", t_in, x_in[[0]], w_in[[0]]),
                           (f"extrapolation, $x_1(0)={x[cold, 0, 0]:.1f}$", t, x[[cold]], w[[cold]]),
                           (f"extrapolation, $x_1(0)={x[hot, 0, 0]:.1f}$", t, x[[hot]], w[[hot]])])


if __name__ == "__main__":
    main()
