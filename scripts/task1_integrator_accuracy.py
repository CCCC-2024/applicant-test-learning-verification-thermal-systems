"""Task 1: accuracy of the self-implemented Euler and RK4 integrators.

Uses the training inputs and initial states with two provisional residuals that satisfy
the certified priors (range [0.2, 1.4], nondecreasing, 0.3-Lipschitz): a smooth one and
a piecewise-linear one with kinks. Errors are measured against scipy's DOP853 at tight
tolerance, driven by the same per-interval loop, so only the step rule differs. The
reference itself is checked against RK4 with far smaller steps and a stricter DOP853.
The level of the kinked residual is arbitrary, so the RK4 error is also computed for other levels.
"""
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from thermal.dynamics import F_LIP, F_RANGE, RESIDUALS, kinked, open_loop
from thermal.files import load, save_figure
from thermal.integrators import euler_step, rk4_step, simulate

METHODS = {"Euler": euler_step, "RK4": rk4_step}
SUBSTEPS = np.array([1, 2, 4, 8, 16, 32, 64])
LEVELS = np.linspace(0.2, 1.35, 24)  # values of the kinked residual for x < 0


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


def vary_level(x0, t, w):
    """Print the error of one RK4 step per sample when the kinked residual starts at other levels.

    The error is measured against 64 steps per sample. The upper kink is where the residual
    reaches its largest value; whether any trajectory gets there depends on the level.
    """
    errors, reached = [], []
    for level in LEVELS:
        coarse, fine = (simulate(open_loop(partial(kinked, level=level), w), x0, t, rk4_step, m) for m in (1, 64))
        errors.append(np.abs(coarse - fine).max())
        reached.append(fine[..., 0].max() > (F_RANGE[1] - level) / F_LIP)
    print(f"\nkinked residual at levels {LEVELS[0]:.2f} to {LEVELS[-1]:.2f}: RK4 error at h={t[1] - t[0]:.2f} "
          f"between {min(errors):.2e} and {max(errors):.2e} (largest at level {LEVELS[np.argmax(errors)]:.2f}); "
          f"upper kink reached at {sum(reached)} levels, the lowest {LEVELS[reached][0]:.2f}")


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
    vary_level(x0, t, w)


if __name__ == "__main__":
    main()
