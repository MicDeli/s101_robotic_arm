"""Execute a tilted Cartesian figure eight using the SO-101 position IK."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from simulation.mujoco_demo import START_Q, SETTLE_TIME_S, TARGET_TOLERANCE_M
from simulation.validate_fk_mujoco import MujocoFK
from src.robot_control import plan_cartesian_waypoints
from src.so101_model import JOINT_LIMITS, JOINT_NAMES
from src.trajectory import figure_eight, interpolate_joint_path

DURATION_S = 8.0
PLAN_SAMPLES = 241
HALF_WIDTH_M = 0.030
HALF_HEIGHT_M = 0.018
TILT_RAD = np.deg2rad(30.0)
MAX_JOINT_STEP_RAD = np.deg2rad(3.0)


def main() -> None:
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

    measured = np.empty_like(reference)
    measured[0] = center

    for step in range(1, move_steps + 1):
        data.ctrl[actuator_ids] = commands[step]
        mujoco.mj_step(model, data)
        mujoco.mj_kinematics(model, data)
        measured[step] = data.site_xpos[sim.site_id]

    for _ in range(int(np.ceil(SETTLE_TIME_S / dt))):
        mujoco.mj_step(model, data)
    mujoco.mj_kinematics(model, data)
    endpoint_error = np.linalg.norm(data.site_xpos[sim.site_id] - reference[-1])

    if not np.all(np.isfinite(measured)) or not np.isfinite(endpoint_error):
        raise SystemExit("Simulation produced a non-finite position.")

    error_mm = 1000.0 * np.linalg.norm(reference - measured, axis=1)
    print(f"Planned waypoints     {PLAN_SAMPLES}")
    print(f"Largest joint step    {np.rad2deg(max_joint_step):.3f} deg")
    print(f"RMS tracking error    {np.sqrt(np.mean(error_mm**2)):.3f} mm")
    print(f"Peak tracking error   {np.max(error_mm):.3f} mm")
    print(f"Settled endpoint error {endpoint_error * 1000:.3f} mm")

    # Project onto the tilted plane so both lobes are visible at equal scale.
    across_axis = np.array([0.0, np.cos(TILT_RAD), np.sin(TILT_RAD)])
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


if __name__ == "__main__":
    main()
