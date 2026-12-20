"""Run one small IK-based Cartesian move in MuJoCo."""

import argparse
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.validate_fk_mujoco import MujocoFK  # noqa: E402
from src.robot_control import plan_cartesian_waypoints  # noqa: E402
from src.so101_model import JOINT_NAMES  # noqa: E402
from src.trajectory import quintic_blend  # noqa: E402

START_Q = np.array([0.2, -0.4, 0.6, -0.3, 0.5])
OFFSET_M = np.array([0.0, 0.0, 0.020])
MOVE_TIME_S = 2.0
SETTLE_TIME_S = 0.5
TARGET_TOLERANCE_M = 0.002


def draw_markers(viewer, start_position, target):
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


def run_move(sim, actuator_ids, start_q, goal_q, start_position, target,
             viewer=None):
    model, data = sim.model, sim.data
    dt = model.opt.timestep
    move_steps = int(np.ceil(MOVE_TIME_S / dt))
    wall_start = time.perf_counter()
    next_frame = wall_start
    frame_period = 1.0 / 60.0

    def sync(sim_time):
        nonlocal next_frame
        if not viewer.is_running():
            return False
        now = time.perf_counter()
        if now >= next_frame:
            draw_markers(viewer, start_position, target)
            viewer.sync()
            next_frame = now + frame_period
        remaining = wall_start + sim_time - time.perf_counter()
        if remaining > 0.0:
            time.sleep(remaining)
        return True

    for step in range(1, move_steps + 1):
        blend = quintic_blend(step / move_steps)
        data.ctrl[actuator_ids] = start_q + blend * (goal_q - start_q)
        mujoco.mj_step(model, data)
        if viewer is not None and not sync(step * dt):
            return False

    data.ctrl[actuator_ids] = goal_q
    settle_steps = int(np.ceil(SETTLE_TIME_S / dt))
    for extra in range(1, settle_steps + 1):
        mujoco.mj_step(model, data)
        if viewer is not None and not sync(MOVE_TIME_S + extra * dt):
            return False

    mujoco.mj_kinematics(model, data)
    return True


def report(sim, target, start_position, residuals):
    actual = sim.data.site_xpos[sim.site_id].copy()
    error = np.linalg.norm(target - actual)
    print(f"Start position  [m]  {start_position.round(5)}")
    print(f"Target position [m]  {target.round(5)}")
    print(f"Final position  [m]  {actual.round(5)}")
    print(f"IK residual     [mm] {residuals[0] * 1000:.3f}")
    print(f"Endpoint error  [mm] {error * 1000:.3f}")
    if not np.isfinite(error) or error > TARGET_TOLERANCE_M:
        raise SystemExit("FAIL: gripper did not reach the target tolerance.")
    print("PASS: gripper reached the target tolerance.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--viewer", action="store_true",
        help="show the move in the interactive MuJoCo viewer",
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

    # Set the initial joint state once. The actuators drive all motion afterward.
    data.qpos[sim.qadr] = START_Q
    data.ctrl[actuator_ids] = START_Q
    mujoco.mj_forward(model, data)

    start_position = data.site_xpos[sim.site_id].copy()
    target = start_position + OFFSET_M

    try:
        # The joint-space blend stays between these checked endpoints.
        joint_plan, residuals = plan_cartesian_waypoints(
            target[None, :],
            data.qpos[sim.qadr],
            command_limits=model.actuator_ctrlrange[actuator_ids],
        )
    except ValueError as error:
        raise SystemExit(str(error)) from None
    start_q, goal_q = joint_plan

    if args.viewer:
        from mujoco import viewer as mujoco_viewer

        with mujoco_viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = 0.5 * (start_position + target)
            viewer.cam.distance = 0.55
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -20.0
            draw_markers(viewer, start_position, target)
            viewer.sync()
            if not run_move(sim, actuator_ids, start_q, goal_q,
                            start_position, target, viewer):
                print("Viewer closed before the move finished.")
                return
            report(sim, target, start_position, residuals)
            while viewer.is_running():
                viewer.sync()
                time.sleep(1.0 / 60.0)
    else:
        run_move(sim, actuator_ids, start_q, goal_q, start_position, target)
        report(sim, target, start_position, residuals)


if __name__ == "__main__":
    main()
