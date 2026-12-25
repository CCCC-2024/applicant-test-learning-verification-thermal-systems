"""Task 1: accuracy of the self-implemented Euler and RK4 integrators.

Uses the training inputs and initial states with two provisional residuals that satisfy
the certified priors (range [0.2, 1.4], nondecreasing, 0.3-Lipschitz): a smooth one and
a piecewise-linear one with kinks. Errors are measured against scipy's DOP853 at tight
tolerance, driven by the same per-interval loop, so only the step rule differs.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from thermal.dynamics import open_loop
from thermal.files import load, save_figure
from thermal.integrators import euler_step, rk4_step, simulate

RESIDUALS = {
    "smooth": lambda x: 0.8 + 0.6 * np.tanh(0.5 * x),
    "kinked": lambda x: np.clip(0.5 + 0.3 * np.maximum(x, 0.0), 0.2, 1.4),
}
METHODS = {"Euler": euler_step, "RK4": rk4_step}
SUBSTEPS = np.array([1, 2, 4, 8, 16, 32, 64])


def dop853_step(F, x, h):
    """One sample interval with adaptive DOP853 (F is autonomous within the interval)."""
    sol = solve_ivp(lambda _, y: F(y.reshape(x.shape)).ravel(), (0, h), x.ravel(),
                    method="DOP853", rtol=1e-12, atol=1e-12)
    return sol.y[:, -1].reshape(x.shape)


def main():
    t, x, w = load("training")
    x0 = x[:, 0]
    h = (t[1] - t[0]) / SUBSTEPS

    fig, axes = plt.subplots(1, len(RESIDUALS), figsize=(9, 3.6), sharey=True)
    for ax, (name, f) in zip(axes, RESIDUALS.items()):
        rhs = open_loop(f, w)
        x_ref = simulate(rhs, x0, t, dop853_step)
        print(f"\nresidual: {name}")
        for label, step in METHODS.items():
            err = np.array([np.abs(simulate(rhs, x0, t, step, m) - x_ref).max() for m in SUBSTEPS])
            order = np.log(err[:-1] / err[1:]) / np.log(h[:-1] / h[1:])
            print(f"  {label:5s} " + "  ".join(f"h={hi:.5f}: {e:.2e}" for hi, e in zip(h, err)))
            print(f"  {label:5s} observed order: " + " ".join(f"{p:.2f}" for p in order))
            ax.loglog(h, err, "o-", label=label)
        ax.set(title=f"{name} residual", xlabel="step size h [h]")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("max abs error vs DOP853 [°C]")
    axes[0].legend()
    save_figure(fig, "task1_convergence")


if __name__ == "__main__":
    main()
