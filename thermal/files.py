"""Where the datasets are read and the results written, relative to the repository root."""
from pathlib import Path

import numpy as np

RESULTS = Path("results")


def load(split):
    """Return (t, x, w) of data/<split>.npz: shapes (K+1,), (N, K+1, 2), (N, K, 5)."""
    data = np.load(f"data/{split}.npz")
    return data["t"], data["x"], data["w"]


def save_figure(fig, name):
    """Write fig to results/figures/<name>.pdf."""
    folder = RESULTS / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(folder / f"{name}.pdf")
