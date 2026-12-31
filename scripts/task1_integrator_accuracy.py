"""Task 1: accuracy of the self-implemented Euler and RK4 integrators.

Uses the training inputs and initial states with two provisional residuals that satisfy
the certified priors (range [0.2, 1.4], nondecreasing, 0.3-Lipschitz): a smooth one and
a piecewise-linear one with kinks. Errors are measured against scipy's DOP853 at tight
tolerance, driven by the same per-interval loop, so only the step rule differs. The
reference itself is checked against RK4 with far smaller steps and a stricter DOP853.
"""
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from thermal.dynamics import RESIDUALS, open_loop
from thermal.files import load, save_figure
from thermal.integrators import euler_step, rk4_step, simulate

METHODS = {"Euler": euler_step, "RK4": rk4_step}
SUBSTEPS = np.array([1, 2, 4, 8, 16, 32, 64])


def dop853_step(F, x, h, tol=1e-12, pieces=1):
    """One sample interval with adaptive DOP853 (F is autonomous within the interval).

    The solver steps are at most h / pieces long.
    """
    sol = solve_ivp(lambda _, y: F(y.reshape(x.shape)).ravel(), (0, h), x.ravel(),
                    method="DOP853", rtol=tol, atol=tol, max_step=h / pieces)
    assert sol.success, sol.message
    return sol.y[:, -1].reshape(x.shape)


def check_reference(rhs, x0, t, x_ref):
    """Print how far the reference x_ref is from two finer RK4 runs and a stricter DOP853."""
    coarse, fine = (simulate(rhs, x0, t, rk4_step, m) for m in (256, 1024))
    strict = simulate(rhs, x0, t, partial(dop853_step, tol=1e-13, pieces=16))
    print(f"  RK4 with 1024 substeps vs: RK4 with 256 {np.abs(fine - coarse).max():.2e}, "
          f"reference {np.abs(fine - x_ref).max():.2e}, "
          f"DOP853 at tolerance 1e-13 with steps <= h/16 {np.abs(fine - strict).max():.2e}")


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
        check_reference(rhs, x0, t, x_ref)
        ax.set(title=f"{name} residual", xlabel="step size h [h]")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("max abs error vs DOP853 [°C]")
    axes[0].legend()
    save_figure(fig, "task1_convergence")


if __name__ == "__main__":
    main()
