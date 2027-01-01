"""Problem data: known two-zone thermal dynamics with an unknown residual f(x1).

State x = (x1, x2). Open loop: input w = (a, u1, u2, d1, d2), matching the data column order.
Closed loop: u_i = OFFSETS[i] + GAINS[i] * x_i, leaving the exogenous signals v = (a, d1, d2).
"""
import numpy as np

A = np.array([[-0.6, 0.2],
              [0.2, -0.5]])
B = np.array([[0.4, -1.0, 0.0, 1.0, 0.0],
              [0.3, 0.0, -1.0, 0.0, 1.0]])

OFFSETS = np.array([1.2, 0.6])
GAINS = np.array([0.3, 0.3])
B_V = B[:, [0, 3, 4]]
V_MAX = np.array([2.0, 0.2, 0.2])  # v ranges over [0, V_MAX]

# Certified properties of the true f; it is also nondecreasing.
F_RANGE = (0.2, 1.4)
F_LIP = 0.3


def kinked(x, level=0.5):
    """Equal to `level` for x < 0, then rising with the largest allowed slope up to the largest value."""
    return np.clip(level + F_LIP * np.maximum(x, 0.0), *F_RANGE)


# Two functions with these properties, for tests that need a known f: one smooth, one with kinks.
RESIDUALS = {"smooth": lambda x: 0.8 + 0.6 * np.tanh(0.5 * x), "kinked": kinked}


def _rhs(matrix, drive, f):
    """rhs(x, k) = matrix x + drive[k] + (f(x1), 0), with drive (..., K, 2) constant per interval."""
    def rhs(x, k):
        dx = x @ matrix.T + drive[..., k, :]
        dx[..., 0] += f(x[..., 0])
        return dx

    return rhs


def open_loop(f, w):
    """Right-hand side on sample interval k for inputs w (..., K, 5) held on each interval."""
    return _rhs(A, w @ B.T, f)


def closed_loop(f, v, offsets=OFFSETS, gains=GAINS):
    """Right-hand side under the feedback law, for exogenous signals v (..., K, 3)."""
    return _rhs(A - np.diag(gains), v @ B_V.T - offsets, f)
