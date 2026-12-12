"""Run one small IK-based Cartesian move in MuJoCo."""

import mujoco
import numpy as np

from simulation.validate_fk_mujoco import MujocoFK
from src.robot_control import plan_cartesian_waypoints
from src.so101_model import JOINT_NAMES
from src.trajectory import quintic_blend

START_Q = np.array([0.2, -0.4, 0.6, -0.3, 0.5])
OFFSET_M = np.array([0.0, 0.0, 0.020])
MOVE_TIME_S = 2.0
SETTLE_TIME_S = 0.5
TARGET_TOLERANCE_M = 0.002


def main() -> None:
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

    dt = model.opt.timestep
    move_steps = int(np.ceil(MOVE_TIME_S / dt))

    for step in range(1, move_steps + 1):
        blend = quintic_blend(step / move_steps)
        data.ctrl[actuator_ids] = start_q + blend * (goal_q - start_q)
        mujoco.mj_step(model, data)

    data.ctrl[actuator_ids] = goal_q
    for _ in range(int(np.ceil(SETTLE_TIME_S / dt))):
        mujoco.mj_step(model, data)

    mujoco.mj_kinematics(model, data)
    actual = data.site_xpos[sim.site_id].copy()
    error = np.linalg.norm(target - actual)

    print(f"Start position  [m]  {start_position.round(5)}")
    print(f"Target position [m]  {target.round(5)}")
    print(f"Final position  [m]  {actual.round(5)}")
    print(f"IK residual     [mm] {residuals[0] * 1000:.3f}")
    print(f"Endpoint error  [mm] {error * 1000:.3f}")

    if not np.isfinite(error) or error > TARGET_TOLERANCE_M:
        raise SystemExit("FAIL: gripper did not reach the target tolerance.")
    print("PASS: gripper reached the target tolerance.")


if __name__ == "__main__":
    main()
