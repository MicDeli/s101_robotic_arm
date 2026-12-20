"""Real-time closed-loop trajectory execution engine for RobotController."""
from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import numpy as np

from .forward_kinematics import forward_kinematics_pose
from .safety import FaultAction
from .so101_model import N_JOINTS
from .state_estimator import RobotState
from .trajectory import Trajectory

if TYPE_CHECKING:
    from .controller import ExecutionResult, RobotController


def _try_replan(ctrl: "RobotController", state: RobotState, goal_q: np.ndarray, cancel: threading.Event) -> Trajectory | None:
    ctrl.metrics.record_replan()
    ctrl.feedback.reset_integral()
    plan = ctrl.planner.plan(state.q_estimated, goal_q, cancel_event=cancel)
    if not plan.success:
        return None
    try:
        new_traj = ctrl.trajectory_gen.from_joint_path(
            plan.path, speed_scale=max(0.4, 0.7 * ctrl._speed_scale), cancel_event=cancel
        )
        return new_traj if ctrl.safety.validate_trajectory(new_traj).safe else None
    except (InterruptedError, ValueError):
        return None


def run_trajectory_loop(
    ctrl: "RobotController",
    trajectory: Trajectory,
    *,
    mode: str = "trajectory",
    cancel_event: threading.Event | None = None,
    hold_s: float = 0.25,
    allow_replan: bool = True,
) -> "ExecutionResult":
    """Execute a validated trajectory under supervisory feedback and safety monitoring."""
    from .controller import ExecutionResult

    cancel = cancel_event or ctrl._active_cancel
    last = ctrl.estimator.last_state
    was_holding = (
        ctrl.backend.is_torque_enabled()
        and last is not None
        and last.is_valid
        and float(np.max(np.abs(last.q_measured - trajectory.positions[0]))) <= np.deg2rad(4.0)
    )
    ctrl.backend.ensure_torque_enabled()
    ctrl.feedback.reset(preserve_integral=was_holding)

    period = 1.0 / ctrl.feedback.config.loop_hz
    active_traj = trajectory
    replan_count = tick = 0
    t_start = t_traj_start = next_tick = ctrl._clock() if ctrl._realtime else 0.0
    hold_until: float | None = None
    last_state: RobotState | None = None

    while True:
        now = ctrl._clock() if ctrl._realtime else (t_start + tick * period)
        tick += 1
        if cancel.is_set():
            if last_state is not None and last_state.is_valid:
                ctrl.backend.send_joint_command(last_state.q_estimated)
            return ExecutionResult(
                False, mode, "Trajectory cancelled; holding current pose.",
                metrics=ctrl.metrics.finalize(execution_time_s=now - t_start),
                trajectory=active_traj, final_state=last_state, cancelled=True,
            )

        t_traj = now - t_traj_start
        if t_traj >= active_traj.duration_s:
            hold_until = now + max(0.0, hold_s) if hold_until is None else hold_until
            q_des, qd_des, qdd_des = active_traj.positions[-1], np.zeros(N_JOINTS), np.zeros(N_JOINTS)
            x_des, holding = active_traj.cartesian_positions[-1], True
        else:
            q_des, qd_des, qdd_des = active_traj.sample(t_traj)
            x_des, holding = forward_kinematics_pose(q_des)[0], False

        state = last_state = ctrl.read_state()
        tau_rigid = ctrl.dynamics.total_torque(q_des, qd_des, qdd_des, include_friction=False)
        fb = ctrl.feedback.step(
            q_des,
            state,
            qd_desired=qd_des,
            qdd_desired=qdd_des,
            x_desired=x_des,
            tau_ff_nm=tau_rigid,
            holding=holding,
        )
        feas = ctrl.dynamics.check_torque_feasibility_from_torque(
            tau_rigid + ctrl.dynamics.friction_torque(qd_des), qd_des
        )
        decision = ctrl.safety.check_runtime(state, fb, torque_feasibility=feas)
        ctrl.metrics.record_tick(now - t_start, state, fb, clearance_m=decision.clearance_m, torque=feas)

        if decision.action != FaultAction.CONTINUE:
            ctrl.metrics.record_safety_intervention()
        if decision.action == FaultAction.EMERGENCY_DISABLE_TORQUE:
            ctrl.backend.disable_torque()
            return ExecutionResult(
                False, mode, f"EMERGENCY torque disable: {'; '.join(decision.reasons)}",
                metrics=ctrl.metrics.finalize(execution_time_s=now - t_start),
                trajectory=active_traj, final_state=state, faulted=True,
            )
        if decision.action in (FaultAction.HOLD_POSITION, FaultAction.CONTROLLED_STOP, FaultAction.FAULT_LOCKOUT):
            if state.is_valid:
                ctrl.backend.send_joint_command(state.q_estimated)
            return ExecutionResult(
                False, mode, f"Stopped ({decision.action.value}): {'; '.join(decision.reasons)}",
                metrics=ctrl.metrics.finalize(execution_time_s=now - t_start),
                trajectory=active_traj, final_state=state, faulted=ctrl.safety.is_faulted,
            )

        if allow_replan and fb.replan_requested and not holding and replan_count < 2 and state.is_valid:
            replan_count += 1
            replanned = _try_replan(ctrl, state, active_traj.positions[-1], cancel)
            if replanned is not None:
                active_traj, t_traj_start, hold_until = replanned, now, None

        cmd_q = np.clip(fb.command_q, ctrl.joint_limits[:, 0], ctrl.joint_limits[:, 1])
        ctrl.backend.send_joint_command(cmd_q)

        if holding and hold_until is not None and now >= hold_until:
            hold_err = float(np.linalg.norm(active_traj.cartesian_positions[-1] - state.ee_position_m))
            return ExecutionResult(
                True, mode, "Completed",
                metrics=ctrl.metrics.finalize(execution_time_s=now - t_start, hold_error_m=hold_err),
                trajectory=active_traj, final_state=state,
            )

        if ctrl._realtime:
            next_tick += period
            dt_sleep = next_tick - ctrl._clock()
            if dt_sleep > 0.0:
                ctrl._sleep(dt_sleep)
            else:
                next_tick = ctrl._clock()
