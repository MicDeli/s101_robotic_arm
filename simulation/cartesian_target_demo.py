"""Prompt for a Cartesian position and execute the planned move in MuJoCo."""

import argparse
from pathlib import Path
import sys
import time

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.mujoco_demo import START_Q, SETTLE_TIME_S, draw_markers  # noqa: E402
from simulation.validate_fk_mujoco import MujocoFK  # noqa: E402
from src.forward_kinematics import forward_kinematics  # noqa: E402
from src.robot_control import (  # noqa: E402
    evaluate_target,
    prompt_and_plan_cartesian_target,
    sample_quintic_joint_path,
)
from src.so101_model import JOINT_NAMES  # noqa: E402

REACH_POSITION_TOL_M = 0.002


def print_plan(plan) -> None:
    print(f"Target position [m]  {np.array2string(plan.target_position, precision=5)}")
    print(f"IK iterations        {plan.ik_result.iterations}")
    print(f"IK residual          {plan.ik_result.position_error * 1000:.3f} mm")
    print(f"Joint solution [deg] {np.array2string(np.degrees(plan.goal_q), precision=2)}")
    print(
        f"Trajectory           {plan.duration:g} s, "
        f"{len(plan.commands)} samples at {plan.command_hz:g} Hz"
    )


def run_plan(sim, actuator_ids, plan, start_position, viewer=None) -> bool:
    model, data = sim.model, sim.data
    dt = model.opt.timestep
    move_steps = int(np.ceil(plan.duration / dt))
    sim_times = np.linspace(0.0, plan.duration, move_steps + 1)
    commands = sample_quintic_joint_path(
        plan.start_q, plan.goal_q, sim_times, plan.duration
    )

    wall_start = time.perf_counter()
    next_frame = wall_start
    frame_period = 1.0 / 60.0

    def sync(sim_time):
        nonlocal next_frame
        if not viewer.is_running():
            return False
        now = time.perf_counter()
        if now >= next_frame:
            draw_markers(viewer, start_position, plan.target_position)
            viewer.sync()
            next_frame = now + frame_period
        remaining = wall_start + sim_time - time.perf_counter()
        if remaining > 0.0:
            time.sleep(remaining)
        return True

    for step in range(1, move_steps + 1):
        data.ctrl[actuator_ids] = commands[step]
        mujoco.mj_step(model, data)
        mujoco.mj_kinematics(model, data)
        if viewer is not None and not sync(step * dt):
            return False

    settle_steps = int(np.ceil(SETTLE_TIME_S / dt))
    for extra in range(1, settle_steps + 1):
        mujoco.mj_step(model, data)
        if viewer is not None and not sync(plan.duration + extra * dt):
            return False

    mujoco.mj_kinematics(model, data)
    return True


def report(plan, q_final) -> None:
    evaluation = evaluate_target(
        plan.target, q_final, position_tol=REACH_POSITION_TOL_M
    )
    achieved = forward_kinematics(q_final)[:3, 3]
    print(f"Final position [m]   {np.array2string(achieved, precision=5)}")
    print(f"Final position error {evaluation.position_error * 1000:.3f} mm")
    print("Orientation          free (position target)")
    if not evaluation.reached:
        raise SystemExit("FAIL: the gripper did not reach the target tolerance.")
    print("PASS: the gripper reached the target tolerance.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--duration", type=float, default=2.0,
        help="Trajectory duration in seconds (default: 2).",
    )
    parser.add_argument(
        "--viewer", action="store_true",
        help="show the move in the interactive MuJoCo viewer",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not np.isfinite(args.duration) or args.duration <= 0.0:
        raise SystemExit("--duration must be positive and finite.")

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
    start_position = data.site_xpos[sim.site_id].copy()

    plan = prompt_and_plan_cartesian_target(
        START_Q,
        duration=args.duration,
        command_limits=model.actuator_ctrlrange[actuator_ids],
    )
    print_plan(plan)

    if args.viewer:
        from mujoco import viewer as mujoco_viewer

        with mujoco_viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = plan.target_position
            viewer.cam.distance = 0.55
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -20.0
            draw_markers(viewer, start_position, plan.target_position)
            viewer.sync()
            if not run_plan(sim, actuator_ids, plan, start_position, viewer):
                print("Viewer closed before the move finished.")
                return
            report(plan, data.qpos[sim.qadr].copy())
            while viewer.is_running():
                viewer.sync()
                time.sleep(1.0 / 60.0)
    else:
        run_plan(sim, actuator_ids, plan, start_position)
        report(plan, data.qpos[sim.qadr].copy())


if __name__ == "__main__":
    main()
