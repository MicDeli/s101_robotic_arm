"""3D visualization of SO-101 collision geometry, obstacles, clearance, and trajectories."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from src.collision import (
    BoxObstacle,
    CapsuleObstacle,
    CollisionChecker,
    CollisionReport,
    SphereObstacle,
)
from src.forward_kinematics import forward_kinematics


def _plot_capsule(ax, p1: np.ndarray, p2: np.ndarray, radius: float, color: str, alpha: float = 0.55) -> None:
    """Render a capsule as a shaded cylinder plus end spheres in Matplotlib 3D."""
    axis = p2 - p1
    length = float(np.linalg.norm(axis))
    # End spheres
    u = np.linspace(0, 2 * np.pi, 14)
    v = np.linspace(0, np.pi, 10)
    sx = radius * np.outer(np.cos(u), np.sin(v))
    sy = radius * np.outer(np.sin(u), np.sin(v))
    sz = radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(p1[0] + sx, p1[1] + sy, p1[2] + sz, color=color, alpha=alpha, linewidth=0)
    if length <= 1e-8:
        return
    ax.plot_surface(p2[0] + sx, p2[1] + sy, p2[2] + sz, color=color, alpha=alpha, linewidth=0)

    ez = axis / length
    ref = np.array([1.0, 0.0, 0.0]) if abs(ez[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    ex = np.cross(ez, ref)
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)

    theta = np.linspace(0, 2 * np.pi, 16)
    z_grid = np.linspace(0.0, length, 2)
    th, zg = np.meshgrid(theta, z_grid)
    pts = (
        p1[:, None, None]
        + zg[None, :, :] * ez[:, None, None]
        + radius * (np.cos(th)[None, :, :] * ex[:, None, None] + np.sin(th)[None, :, :] * ey[:, None, None])
    )
    ax.plot_surface(pts[0], pts[1], pts[2], color=color, alpha=alpha, linewidth=0)


def _plot_box(ax, lo: np.ndarray, hi: np.ndarray, color: str = "#d95f02") -> None:
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    x0, y0, z0 = lo
    x1, y1, z1 = hi
    faces = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    ax.add_collection3d(Poly3DCollection(faces, facecolors=color, linewidths=0.8, edgecolors="#5c2800", alpha=0.45))


def render_scene(
    checker: CollisionChecker,
    q: np.ndarray,
    *,
    trajectory: Sequence[np.ndarray] | np.ndarray | None = None,
    output_path: str | Path | None = None,
    title: str | None = None,
    show: bool = False,
) -> CollisionReport:
    """Render robot capsules, obstacles, collision regions, min clearance, and trajectory."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report = checker.check_configuration(q)
    violating_links = {pair_item for detail in report.violations for pair_item in detail.pair}

    fig = plt.figure(figsize=(8, 6.5), layout="constrained")
    ax = fig.add_subplot(111, projection="3d")

    # Ground / table plane
    gx, gy = np.meshgrid(np.linspace(-0.35, 0.45, 9), np.linspace(-0.40, 0.40, 9))
    gz = np.full_like(gx, checker.config.table_z_m)
    ax.plot_surface(gx, gy, gz, color="#9e9e9e", alpha=0.18, linewidth=0)

    # Robot capsules
    for cap in report.link_capsules:
        if cap.name in violating_links:
            color = "#d62728" if report.in_collision else "#ff7f0e"
        else:
            color = "#2ca02c"
        _plot_capsule(ax, cap.p1, cap.p2, cap.radius_m, color=color, alpha=0.65)

    # Obstacles
    for obs in checker.obstacles:
        if isinstance(obs, SphereObstacle):
            _plot_capsule(
                ax,
                np.asarray(obs.center_m),
                np.asarray(obs.center_m),
                obs.radius_m,
                color="#d95f02",
                alpha=0.5,
            )
        elif isinstance(obs, BoxObstacle):
            _plot_box(ax, np.asarray(obs.min_corner_m), np.asarray(obs.max_corner_m))
        elif isinstance(obs, CapsuleObstacle):
            _plot_capsule(
                ax,
                np.asarray(obs.p1_m),
                np.asarray(obs.p2_m),
                obs.radius_m,
                color="#d95f02",
                alpha=0.5,
            )

    # Closest clearance witness line
    pa, pb = report.closest_points_m
    ax.plot([pa[0], pb[0]], [pa[1], pb[1]], [pa[2], pb[2]], "k--", lw=1.8, label=f"Min clearance: {report.min_clearance_m*1000:.1f} mm ({report.closest_pair[0]}-{report.closest_pair[1]})")

    # Collision region markers
    for detail in report.violations:
        mid = 0.5 * (detail.point_a_m + detail.point_b_m)
        ax.scatter([mid[0]], [mid[1]], [mid[2]], color="#d62728", s=60, marker="x")

    # Planned trajectory (end-effector path)
    if trajectory is not None and len(trajectory) > 0:
        ee_pts = np.array([forward_kinematics(qi)[:3, 3] for qi in trajectory])
        ax.plot(ee_pts[:, 0], ee_pts[:, 1], ee_pts[:, 2], color="#1f77b4", lw=2.2, label="Planned EE trajectory")
        ax.scatter(ee_pts[[0, -1], 0], ee_pts[[0, -1], 1], ee_pts[[0, -1], 2], color=["#17becf", "#9467bd"], s=45)

    ax.set(
        xlim=(-0.30, 0.45),
        ylim=(-0.38, 0.38),
        zlim=(checker.config.table_z_m - 0.02, 0.45),
        xlabel="X [m]",
        ylabel="Y [m]",
        zlabel="Z [m]",
        title=title or f"SO-101 Scene (min clearance = {report.min_clearance_m * 1000:.1f} mm)",
    )
    ax.legend(loc="upper left", fontsize=8)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180)
    if show:
        plt.show()
    plt.close(fig)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q", type=float, nargs=5, default=[0.2, -0.4, 0.6, -0.3, 0.5])
    parser.add_argument("--output", type=Path, default=Path("results/figures/scene_visualization.png"))
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    checker = CollisionChecker(
        obstacles=[BoxObstacle("demo_block", (0.18, -0.05, 0.0), (0.25, 0.05, 0.16))]
    )
    rep = render_scene(checker, np.array(args.q), output_path=args.output, show=args.show)
    print(f"Saved {args.output} (min clearance {rep.min_clearance_m * 1000:.2f} mm, collision={rep.in_collision})")


if __name__ == "__main__":
    main()
