"""PCA trajectories and final-step pulls for ICANN AM-LTC."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from torch import Tensor


def render_trace(trace: dict[str, Tensor], output_dir: Path, *, max_points: int, movement_samples: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    hidden = trace["hidden_tbh"].numpy()
    provisional = trace["h_bar_tbh"].numpy()
    step_count, batch_size, width = hidden.shape
    flat = hidden.reshape(-1, width)
    stride = max(1, (flat.shape[0] + max_points - 1) // max_points)
    sample = flat[::stride]
    center = sample.mean(axis=0)
    _, _, components = np.linalg.svd(sample - center, full_matrices=False)
    basis = np.zeros((width, 2), dtype=hidden.dtype)
    dim = min(2, components.shape[0])
    basis[:, :dim] = components[:dim].T

    trajectory_ids = np.linspace(0, batch_size - 1, min(batch_size, 8), dtype=int)
    time_ids = np.linspace(0, step_count - 1, min(step_count, max_points), dtype=int)
    trajectories = (hidden[time_ids][:, trajectory_ids] - center) @ basis
    arrow_ids = np.linspace(0, batch_size - 1, min(batch_size, movement_samples), dtype=int)
    head = (hidden[-1, arrow_ids] - center) @ basis
    tail = (provisional[-1, arrow_ids] - center) @ basis
    delta = head - tail

    fig, (ax_traj, ax_pull) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for trajectory in trajectories.transpose(1, 0, 2):
        (line,) = ax_traj.plot(trajectory[:, 0], trajectory[:, 1], linewidth=1.1)
        ax_traj.scatter(*trajectory[0], color=line.get_color(), marker="o", s=18)
        ax_traj.scatter(*trajectory[-1], color=line.get_color(), marker="s", s=18)
    ax_pull.scatter(tail[:, 0], tail[:, 1], s=15, color="C0", label="Provisional state")
    ax_pull.scatter(head[:, 0], head[:, 1], s=18, color="C1", label="Corrected state")
    ax_pull.quiver(tail[:, 0], tail[:, 1], delta[:, 0], delta[:, 1], angles="xy", scale_units="xy", scale=1)
    ax_pull.legend(loc="best", fontsize=8)
    ax_traj.set(title="Corrected trajectories")
    ax_pull.set(title="Final timestep pulls")
    for ax in (ax_traj, ax_pull):
        ax.set(xlabel="PC 1", ylabel="PC 2")
    out = output_dir / "trajectories_and_pulls.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return {"output_dir": str(output_dir), "images": {"viz/trajectories_and_pulls": str(out)}}
