"""Centralized safety manager and fault recovery for the SO-101 robotic arm.

Monitors 9 signals (joint limits, velocity, acceleration, estimated torque,
current, temperature, tracking error, collision clearance, state validity) and
maps each failure mode to a safe response (torque disable is reserved ONLY for
thermal/over-current hazards to avoid gravity drops).
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from .collision import CollisionChecker
from .config import SafetyConfig
from .dynamics import SO101Dynamics, TorqueFeasibilityResult
from .feedback_controller import FeedbackResponse, TrackingStatus
from .forward_kinematics import forward_kinematics_positions
from .so101_model import JOINT_LIMITS
from .state_estimator import RobotState

if TYPE_CHECKING:
    from .trajectory import Trajectory


class FaultAction(str, Enum):
    """Failure-mode-specific safety actions."""

    CONTINUE = "continue"
    SLOW_DOWN = "slow_down"
    HOLD_POSITION = "hold_position"
    CONTROLLED_STOP = "controlled_stop"
    FAULT_LOCKOUT = "fault_lockout"
    EMERGENCY_DISABLE_TORQUE = "emergency_disable_torque"


_ACTION_SEVERITY = {
    FaultAction.CONTINUE: 0,
    FaultAction.SLOW_DOWN: 1,
    FaultAction.HOLD_POSITION: 2,
    FaultAction.CONTROLLED_STOP: 3,
    FaultAction.FAULT_LOCKOUT: 4,
    FaultAction.EMERGENCY_DISABLE_TORQUE: 5,
}
_LOCKOUT_ACTIONS = (
    FaultAction.CONTROLLED_STOP,
    FaultAction.FAULT_LOCKOUT,
    FaultAction.EMERGENCY_DISABLE_TORQUE,
)


@dataclass(frozen=True)
class SafetyEvent:
    timestamp_s: float
    severity: str
    category: str
    message: str
    action: FaultAction


@dataclass(frozen=True)
class SafetyCheckResult:
    safe: bool
    reasons: tuple[str, ...]
    min_clearance_m: float
    min_joint_margin_rad: float
    peak_estimated_torque_nm: float


@dataclass(frozen=True)
class SafetyDecision:
    action: FaultAction
    safe_to_continue: bool
    reasons: tuple[str, ...]
    clearance_m: float


class SafetyManager:
    """Centralized pre-flight validator, runtime monitor, and fault state machine."""

    def __init__(
        self,
        config: SafetyConfig | None = None,
        *,
        collision_checker: CollisionChecker | None = None,
        dynamics: SO101Dynamics | None = None,
        joint_limits: np.ndarray | None = None,
    ) -> None:
        self.config = config or SafetyConfig()
        self.collision = collision_checker or CollisionChecker()
        self.dynamics = dynamics or SO101Dynamics()
        self.joint_limits = JOINT_LIMITS.copy() if joint_limits is None else np.asarray(joint_limits, dtype=float)
        self._faulted = False
        self._active_faults: list[str] = []
        self._events: list[SafetyEvent] = []

    @property
    def is_faulted(self) -> bool:
        return self._faulted

    @property
    def active_faults(self) -> tuple[str, ...]:
        return tuple(self._active_faults)

    @property
    def events(self) -> tuple[SafetyEvent, ...]:
        return tuple(self._events)

    @property
    def intervention_count(self) -> int:
        return sum(1 for e in self._events if e.action != FaultAction.CONTINUE)

    def _log(self, ts: float, severity: str, category: str, message: str, action: FaultAction) -> None:
        self._events.append(SafetyEvent(ts, severity, category, message, action))

    def check_workspace_point(self, xyz: np.ndarray) -> tuple[bool, str]:
        """Verify end-effector point lies outside prohibited floor/out-of-reach zones."""
        p = np.asarray(xyz, dtype=float).reshape(3)
        if not np.all(np.isfinite(p)):
            return False, "Non-finite Cartesian coordinate."
        if p[2] < self.config.workspace_z_min_m:
            return False, f"EE height z={p[2]*1000:.1f} mm below floor limit {self.config.workspace_z_min_m*1000:.1f} mm."
        if float(np.linalg.norm(p)) > self.config.workspace_radius_max_m:
            return False, f"EE radius {np.linalg.norm(p)*1000:.1f} mm exceeds max {self.config.workspace_radius_max_m*1000:.1f} mm."
        return True, "OK"

    def validate_trajectory(self, trajectory: "Trajectory") -> SafetyCheckResult:
        """Reject any trajectory violating limits, workspace, collision, or torque bounds."""
        reasons: list[str] = []
        q_min, q_max = self.joint_limits[:, 0], self.joint_limits[:, 1]
        min_margin = float(np.min(np.minimum(trajectory.positions - q_min[None, :], q_max[None, :] - trajectory.positions)))
        if min_margin < -1e-6:
            reasons.append(f"Joint position limit violated (min margin {np.rad2deg(min_margin):.2f} deg).")

        peak_vel = float(np.max(np.abs(trajectory.velocities)))
        if peak_vel > self.config.max_joint_vel_rad_s + 1e-6:
            reasons.append(f"Joint velocity {peak_vel:.2f} rad/s exceeds limit {self.config.max_joint_vel_rad_s:.2f}.")

        peak_acc = float(np.max(np.abs(trajectory.accelerations)))
        if peak_acc > self.config.max_joint_acc_rad_s2 + 1e-6:
            reasons.append(f"Joint acceleration {peak_acc:.2f} rad/s^2 exceeds limit {self.config.max_joint_acc_rad_s2:.2f}.")

        pts = forward_kinematics_positions(trajectory.positions)
        if not np.all(np.isfinite(pts)):
            bad_idx = int(np.flatnonzero(~np.all(np.isfinite(pts), axis=1))[0])
            _, msg = self.check_workspace_point(pts[bad_idx])
            reasons.append(f"Waypoint {bad_idx}: {msg}")
        else:
            below = np.flatnonzero(pts[:, 2] < self.config.workspace_z_min_m)
            too_far = np.flatnonzero(np.linalg.norm(pts, axis=1) > self.config.workspace_radius_max_m)
            bad = np.concatenate([below, too_far])
            if bad.size:
                bad_idx = int(np.min(bad))
                _, msg = self.check_workspace_point(pts[bad_idx])
                reasons.append(f"Waypoint {bad_idx}: {msg}")

        col_rep = self.collision.check_trajectory(trajectory.positions)
        if col_rep.in_collision or col_rep.min_clearance_m < self.config.min_clearance_m:
            reasons.append(
                f"Collision/clearance violation: min={col_rep.min_clearance_m*1000:.1f} mm "
                f"(pair={col_rep.closest_pair}, required>={self.config.min_clearance_m*1000:.1f} mm)."
            )

        peak_tau = 0.0
        step = max(1, len(trajectory.positions) // 60)
        for idx in range(0, len(trajectory.positions), step):
            feas = self.dynamics.check_torque_feasibility(
                trajectory.positions[idx], trajectory.velocities[idx], trajectory.accelerations[idx]
            )
            peak_tau = max(peak_tau, float(np.max(np.abs(feas.estimated_torque_nm))))
            if not feas.feasible:
                reasons.append(f"Torque limit exceeded at sample {idx}: {feas.violating_joints}")
                break

        safe = not reasons
        if not safe:
            self._log(time.perf_counter(), "fault", "trajectory_validation", "; ".join(reasons), FaultAction.FAULT_LOCKOUT)
        return SafetyCheckResult(safe, tuple(reasons), col_rep.min_clearance_m, min_margin, peak_tau)

    def check_runtime(
        self,
        state: RobotState,
        feedback: FeedbackResponse | None = None,
        torque_feasibility: TorqueFeasibilityResult | None = None,
    ) -> SafetyDecision:
        """Evaluate all 9 runtime safety monitors and choose failure-mode response."""
        if self._faulted:
            return SafetyDecision(FaultAction.FAULT_LOCKOUT, False, tuple(self._active_faults), 0.0)

        reasons: list[str] = []
        action = FaultAction.CONTINUE

        def escalate(new_action: FaultAction, category: str, msg: str, severity: str = "fault") -> None:
            nonlocal action
            reasons.append(msg)
            if _ACTION_SEVERITY[new_action] > _ACTION_SEVERITY[action]:
                action = new_action
            self._log(state.timestamp_s, severity, category, msg, new_action)

        # 1. State validity & comm loss (hold/stop, never torque-drop).
        if not state.is_valid or state.is_stale:
            escalate(
                FaultAction.HOLD_POSITION if state.consecutive_comm_failures < 3 else FaultAction.CONTROLLED_STOP,
                "state_validity",
                f"Telemetry invalid/stale (failures={state.consecutive_comm_failures}, flags={state.abnormal_flags})",
            )

        # 2. Hardware thermal / current / voltage limits.
        temps = state.temperature_c[np.isfinite(state.temperature_c)]
        if temps.size and float(np.max(temps)) >= self.config.max_temp_c:
            escalate(
                FaultAction.EMERGENCY_DISABLE_TORQUE, "temperature",
                f"Motor over-temperature {float(np.max(temps)):.1f} C >= {self.config.max_temp_c:.1f} C", "emergency",
            )
        if state.current_ma is not None:
            curs = state.current_ma[np.isfinite(state.current_ma)]
            if curs.size and float(np.max(np.abs(curs))) >= self.config.max_current_ma:
                escalate(
                    FaultAction.EMERGENCY_DISABLE_TORQUE, "current",
                    f"Motor over-current {float(np.max(np.abs(curs))):.0f} mA >= {self.config.max_current_ma:.0f} mA", "emergency",
                )
        volts = state.voltage_v[np.isfinite(state.voltage_v)]
        if volts.size:
            v_min, v_max = float(np.min(volts)), float(np.max(volts))
            if v_min < self.config.min_voltage_v or v_max > self.config.max_voltage_v:
                escalate(FaultAction.CONTROLLED_STOP, "voltage", f"Bus voltage out of range [{v_min:.2f}, {v_max:.2f}] V")

        # 3. Kinematic limits, workspace, collision, and torque.
        q = state.q_estimated
        if np.any(q < self.joint_limits[:, 0] - 0.05) or np.any(q > self.joint_limits[:, 1] + 0.05):
            escalate(FaultAction.CONTROLLED_STOP, "joint_limits", "Estimated joint position outside limits.")
        if float(np.max(np.abs(state.qd_estimated))) > self.config.max_joint_vel_rad_s:
            escalate(FaultAction.SLOW_DOWN, "velocity", "Joint velocity exceeded safety limit.", "warn")
        if float(np.max(np.abs(state.qdd_estimated))) > self.config.max_joint_acc_rad_s2:
            escalate(FaultAction.SLOW_DOWN, "acceleration", "Joint acceleration exceeded safety limit.", "warn")

        ws_ok, ws_msg = self.check_workspace_point(state.ee_position_m)
        if not ws_ok:
            escalate(FaultAction.CONTROLLED_STOP, "workspace", ws_msg)

        col_rep = self.collision.check_configuration(q)
        if col_rep.in_collision or col_rep.min_clearance_m < self.config.min_clearance_m:
            escalate(
                FaultAction.CONTROLLED_STOP, "collision",
                f"Runtime collision/clearance violation: {col_rep.min_clearance_m*1000:.1f} mm ({col_rep.closest_pair})",
            )

        feas = torque_feasibility or self.dynamics.check_torque_feasibility(q, state.qd_estimated, state.qdd_estimated)
        if not feas.feasible:
            escalate(FaultAction.SLOW_DOWN, "torque_demand", f"Estimated torque exceeded safe envelope on {feas.violating_joints}", "warn")

        # 4. Feedback tracking errors & status.
        if feedback is not None:
            self._check_feedback(feedback, escalate)

        if action in _LOCKOUT_ACTIONS:
            self._faulted = True
            self._active_faults = list(reasons)
        return SafetyDecision(action, action in (FaultAction.CONTINUE, FaultAction.SLOW_DOWN), tuple(reasons), col_rep.min_clearance_m)

    def _check_feedback(self, feedback: FeedbackResponse, escalate) -> None:
        if feedback.status == TrackingStatus.COMMUNICATION_FAILURE:
            escalate(FaultAction.HOLD_POSITION, "comm_failure", feedback.diagnostics)
        elif feedback.status == TrackingStatus.PERSISTENT_POSITION_LOSS:
            escalate(FaultAction.CONTROLLED_STOP, "tracking_loss", feedback.diagnostics)
        elif feedback.status == TrackingStatus.MOTOR_SATURATION:
            escalate(
                FaultAction.CONTROLLED_STOP if feedback.stop_requested else FaultAction.SLOW_DOWN,
                "motor_saturation", feedback.diagnostics, "fault" if feedback.stop_requested else "warn",
            )
        elif (
            feedback.max_joint_error_rad > self.config.max_tracking_error_rad
            or feedback.cartesian_error_m > self.config.max_cartesian_error_m
        ):
            escalate(
                FaultAction.CONTROLLED_STOP, "tracking_error",
                f"Tracking error exceeded hard cap (joint={np.rad2deg(feedback.max_joint_error_rad):.1f} deg, cart={feedback.cartesian_error_m*1000:.1f} mm)",
            )

    def recover(self, state: RobotState) -> tuple[bool, str]:
        """Verify healthy telemetry, thermal/voltage bounds, and clearance before clearing lockout."""
        if not state.is_valid or state.is_stale:
            return False, f"Cannot recover: state invalid/stale ({state.abnormal_flags})."
        temps = state.temperature_c[np.isfinite(state.temperature_c)]
        if temps.size and float(np.max(temps)) >= self.config.max_temp_c:
            return False, f"Cannot recover: motor temperature too high ({float(np.max(temps)):.1f} C)."
        volts = state.voltage_v[np.isfinite(state.voltage_v)]
        if volts.size and (float(np.min(volts)) < self.config.min_voltage_v or float(np.max(volts)) > self.config.max_voltage_v):
            return False, "Cannot recover: voltage out of safe range."
        col_rep = self.collision.check_configuration(state.q_estimated)
        if col_rep.in_collision:
            return False, f"Cannot recover: arm currently in collision ({col_rep.closest_pair})."

        self._faulted = False
        self._active_faults.clear()
        self._log(state.timestamp_s, "info", "recovery", "Fault lockout cleared after health check.", FaultAction.CONTINUE)
        return True, "Recovered: safety lockout cleared."
