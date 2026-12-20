"""Execute the SO-101 figure-eight trajectory in MuJoCo."""

import argparse
from pathlib import Path
import sys
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.validate_fk_mujoco import MujocoFK  # noqa: E402
from src.robot_control import plan_cartesian_waypoints  # noqa: E402
from src.so101_model import JOINT_LIMITS, JOINT_NAMES  # noqa: E402
from src.trajectory import figure_eight, interpolate_joint_path  # noqa: E402

START_Q = np.array([0.2, -0.4, 0.6, -0.3, 0.5])
SETTLE_TIME_S = 0.5
TARGET_TOLERANCE_M = 0.002
DURATION_S = 8.0
PLAN_SAMPLES = 241
HALF_WIDTH_M = 0.1
HALF_HEIGHT_M = 0.06
TILT_RAD = np.deg2rad(45.0)
MAX_JOINT_STEP_RAD = np.deg2rad(3.0)


def draw_markers(viewer, start_position, target):
    """Draw a start marker and the target marker in the viewer scene."""
    scn = viewer.user_scn
    scn.ngeom = 0
    identity = np.eye(3).ravel()
    for point, radius, color in (
        (start_position, 0.004, np.array([0.2, 0.45, 1.0, 0.9])),
        (target, 0.006, np.array([1.0, 0.4, 0.1, 0.95])),
    ):
        if scn.ngeom >= scn.maxgeom:
            break
        geom = scn.geoms[scn.ngeom]
        scn.ngeom += 1
        mujoco.mjv_initGeom(
            geom, mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0.0, 0.0]), point, identity, color,
        )


def draw_path(viewer, reference, current_index):
    """Draw the commanded loop and the current target in the viewer scene."""
    scn = viewer.user_scn
    scn.ngeom = 0
    stride = max(1, len(reference) // 80)
    identity = np.eye(3).ravel()
    path_color = np.array([0.2, 0.85, 0.3, 0.9])
    target_color = np.array([1.0, 0.4, 0.1, 0.95])
    for point in reference[::stride]:
        if scn.ngeom >= scn.maxgeom:
            break
        geom = scn.geoms[scn.ngeom]
        scn.ngeom += 1
        mujoco.mjv_initGeom(
            geom, mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.0025, 0.0, 0.0]), point, identity, path_color,
        )
    if scn.ngeom < scn.maxgeom:
        geom = scn.geoms[scn.ngeom]
        scn.ngeom += 1
        target = reference[min(current_index, len(reference) - 1)]
        mujoco.mjv_initGeom(
            geom, mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([0.0055, 0.0, 0.0]), target, identity, target_color,
        )


def run_trajectory(sim, actuator_ids, commands, reference, settle_time,
                   viewer=None):
    """Step through the command stream, optionally syncing a passive viewer."""
    model, data = sim.model, sim.data
    dt = model.opt.timestep
    measured = np.empty_like(reference)
    measured[0] = reference[0]
    n_steps = len(commands) - 1
    wall_start = time.perf_counter()
    next_frame = wall_start
    frame_period = 1.0 / 60.0

    def sync(step_index, sim_time):
        nonlocal next_frame
        if not viewer.is_running():
            return False
        now = time.perf_counter()
        if now >= next_frame:
            draw_path(viewer, reference, step_index)
            viewer.sync()
            next_frame = now + frame_period
        remaining = wall_start + sim_time - time.perf_counter()
        if remaining > 0.0:
            time.sleep(remaining)
        return True

    for step in range(1, n_steps + 1):
        data.ctrl[actuator_ids] = commands[step]
        mujoco.mj_step(model, data)
        mujoco.mj_kinematics(model, data)
        measured[step] = data.site_xpos[sim.site_id]
        if viewer is not None and not sync(step, step * dt):
            return measured[:step + 1], False

    settle_steps = int(np.ceil(settle_time / dt))
    for extra in range(1, settle_steps + 1):
        mujoco.mj_step(model, data)
        if viewer is not None and not sync(n_steps, n_steps * dt + extra * dt):
            return measured, False
    mujoco.mj_kinematics(model, data)
    return measured, True


def execute(sim, actuator_ids, commands, reference, viewer=None):
    """Run the simulation, report tracking errors and save the tracking plot."""
    data = sim.data
    measured, completed = run_trajectory(
        sim, actuator_ids, commands, reference, SETTLE_TIME_S, viewer
    )
    if not completed:
        print("Viewer closed before the trajectory finished.")
        return False

    endpoint_error = np.linalg.norm(data.site_xpos[sim.site_id] - reference[-1])
    if not np.all(np.isfinite(measured)) or not np.isfinite(endpoint_error):
        raise SystemExit("Simulation produced a non-finite position.")

    error_mm = 1000.0 * np.linalg.norm(reference - measured, axis=1)
    print(f"Planned waypoints     {PLAN_SAMPLES}")
    print(f"RMS tracking error    {np.sqrt(np.mean(error_mm**2)):.3f} mm")
    print(f"Peak tracking error   {np.max(error_mm):.3f} mm")
    print(f"Settled endpoint error {endpoint_error * 1000:.3f} mm")

    # Project onto the tilted plane so both lobes are visible at equal scale.
    across_axis = np.array([0.0, np.cos(TILT_RAD), np.sin(TILT_RAD)])
    center = reference[0]
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for path, label in ((reference, "Commanded"), (measured, "MuJoCo")):
        relative_mm = 1000.0 * (path - center)
        ax.plot(relative_mm[:, 0], relative_mm @ across_axis, label=label)
    ax.set(
        xlabel="Along base x [mm]",
        ylabel="Across tilted plane [mm]",
        aspect="equal",
    )
    ax.grid(alpha=0.3)
    ax.legend()

    output = Path("results/figures/figure_eight_tracking.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved tracking plot to {output}")

    if endpoint_error > TARGET_TOLERANCE_M:
        raise SystemExit("FAIL: gripper finished outside the endpoint tolerance.")
    print("PASS: gripper returned within the endpoint tolerance.")
    return True


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--viewer", action="store_true",
        help="show the trajectory in the interactive MuJoCo viewer",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sim = MujocoFK()
    model, data = sim.model, sim.data
    actuator_ids = np.array([
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        for name in JOINT_NAMES
    ])
    if np.any(actuator_ids < 0):
        raise SystemExit("MuJoCo is missing an arm position actuator.")

    data.qpos[sim.qadr] = START_Q
    data.ctrl[actuator_ids] = START_Q
    mujoco.mj_forward(model, data)
    center = data.site_xpos[sim.site_id].copy()

    plan_progress = np.linspace(0.0, 1.0, PLAN_SAMPLES)
    waypoints = figure_eight(
        center, plan_progress, half_width_m=HALF_WIDTH_M,
        half_height_m=HALF_HEIGHT_M, tilt_rad=TILT_RAD,
    )
    command_limits = model.actuator_ctrlrange[actuator_ids]
    try:
        joint_plan, _ = plan_cartesian_waypoints(
            waypoints[1:],
            data.qpos[sim.qadr],
            command_limits=command_limits,
            position_tol=2e-5,
            max_joint_step=MAX_JOINT_STEP_RAD,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None

    max_joint_step = np.max(np.abs(np.diff(joint_plan, axis=0)))
    dt = model.opt.timestep
    move_steps = int(np.ceil(DURATION_S / dt))
    run_progress = np.linspace(0.0, 1.0, move_steps + 1)
    reference = figure_eight(
        center, run_progress, half_width_m=HALF_WIDTH_M,
        half_height_m=HALF_HEIGHT_M, tilt_rad=TILT_RAD,
    )
    commands = interpolate_joint_path(joint_plan, run_progress)

    joint_min, joint_max = JOINT_LIMITS.T
    ctrl_min, ctrl_max = command_limits.T
    lower = np.maximum(joint_min, ctrl_min)
    upper = np.minimum(joint_max, ctrl_max)
    limit_margin_deg = np.rad2deg(
        np.min(np.minimum(commands - lower, upper - commands), axis=0)
    )
    peak_speed_deg_s = np.rad2deg(
        np.max(np.abs(np.diff(commands, axis=0)), axis=0) / dt
    )
    for name, margin, speed in zip(JOINT_NAMES, limit_margin_deg, peak_speed_deg_s):
        print(
            f"{name:<15}  limit margin {margin:7.2f} deg"
            f"  peak command speed {speed:7.2f} deg/s"
        )
    print(f"Largest joint step    {np.rad2deg(max_joint_step):.3f} deg")

    if args.viewer:
        from mujoco import viewer as mujoco_viewer

        with mujoco_viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = center
            viewer.cam.distance = 0.7
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -20.0
            draw_path(viewer, reference, 0)
            viewer.sync()
            if execute(sim, actuator_ids, commands, reference, viewer):
                while viewer.is_running():
                    viewer.sync()
                    time.sleep(1.0 / 60.0)
    else:
        execute(sim, actuator_ids, commands, reference)


if __name__ == "__main__":
    main()
