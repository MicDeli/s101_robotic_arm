"""Tracking, dynamics, and 3D scene plots for figure-eight hardware/simulation runs."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.controller import RobotController
from src.figure_eight import TILT_RAD
from src.so101_model import JOINT_NAMES, START_Q
from src.trajectory import Trajectory
from tools.visualize_scene import render_scene


def save_figure_eight_plots(
    center: np.ndarray,
    traj: Trajectory,
    controller: RobotController,
    out_dir: Path,
    *,
    tag: str = "hardware",
) -> tuple[Path, Path]:
    """Save 3-panel tracking/dynamics plot and 3D collision-scene plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hist = controller.feedback.history
    t = np.array([r.timestamp_s for r in hist], dtype=float)
    t = t - t[0] if len(t) else t
    q_des = np.rad2deg(np.array([r.q_desired for r in hist], dtype=float))
    q_act = np.rad2deg(np.array([r.q_actual for r in hist], dtype=float))
    x_des = np.array([r.x_desired for r in hist], dtype=float)
    x_act = np.array([r.x_actual for r in hist], dtype=float)
    cart_err_mm = np.array([r.cartesian_error_m * 1000.0 for r in hist], dtype=float)
    est_tau = np.array(
        [controller.dynamics.inverse_dynamics(r.q_actual, r.qd_actual, r.qdd_actual).total_nm for r in hist],
        dtype=float,
    )

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    across_axis = np.array([0.0, np.cos(TILT_RAD), np.sin(TILT_RAD)])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")

    ax = axes[0]
    for path, label in ((x_des, "Commanded"), (x_act, f"{tag.title()} (StateEstimator FK)")):
        rel = 1000.0 * (path - center)
        ax.plot(rel[:, 0], rel @ across_axis, label=label)
    ax.set(
        xlabel="Along base x [mm]",
        ylabel="Across tilted plane [mm]",
        aspect="equal",
        title=f"SO-101 figure eight ({tag})",
    )
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    for j, name in enumerate(JOINT_NAMES):
        (line,) = ax.plot(t, q_des[:, j], "--", lw=1.0)
        ax.plot(t, q_act[:, j], color=line.get_color(), lw=1.4, label=name)
    ax.set(xlabel="Time [s]", ylabel="Joint angle [deg]", title="Joints (dashed=cmd, solid=est)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(t, cart_err_mm, color="#1f77b4", lw=1.5, label="Cartesian error [mm]")
    ax.set(xlabel="Time [s]", ylabel="Tracking error [mm]", title="Tracking Error & Est. Peak Torque")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(t, np.max(np.abs(est_tau), axis=1), color="#d62728", lw=1.2, alpha=0.8, label="Est. peak torque [N*m]")
    ax2.set_ylabel("Est. peak torque [N*m]", color="#d62728")
    l1, lab1 = ax.get_legend_handles_labels()
    l2, lab2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lab1 + lab2, fontsize=8, loc="upper right")

    track_fig = fig_dir / f"figure_eight_{tag}.png"
    fig.savefig(track_fig, dpi=180)
    plt.close(fig)

    scene_fig = fig_dir / f"figure_eight_{tag}_scene.png"
    render_scene(
        controller.collision,
        START_Q,
        trajectory=traj.positions,
        output_path=scene_fig,
        title=f"SO-101 Figure Eight 3D Scene ({tag})",
    )
    return track_fig, scene_fig
