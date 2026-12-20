"""Outer-loop supervisory feedback controller for the SO-101 robotic arm.

The STS3215 servos run their own embedded position PID. This module adds
joint/Cartesian tracking error monitoring, 5-mode disturbance/fault
classification, bounded inverse-dynamics + velocity-preview feedforward, and
deadband/anti-windup/slew-limited outer PI trim.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .compensation import GravityCompensationFeedforward
from .config import FeedbackConfig
from .forward_kinematics import forward_kinematics_pose
from .so101_model import N_JOINTS
from .state_estimator import RobotState


class TrackingStatus(str, Enum):
    NORMAL = "normal"
    TEMPORARY_DISTURBANCE = "temporary_disturbance"
    MOTOR_SATURATION = "motor_saturation"
    PERSISTENT_POSITION_LOSS = "persistent_position_loss"
    COMMUNICATION_FAILURE = "communication_failure"


@dataclass(frozen=True)
class FeedbackResponse:
    """Single-cycle supervisory feedback telemetry and commanded position."""

    timestamp_s: float
    q_desired: np.ndarray
    q_actual: np.ndarray
    e_joint: np.ndarray
    x_desired: np.ndarray
    x_actual: np.ndarray
    e_cartesian: np.ndarray
    cartesian_error_m: float
    max_joint_error_rad: float
    qd_actual: np.ndarray
    qdd_actual: np.ndarray
    status: TrackingStatus
    command_q: np.ndarray
    feedforward_offset_rad: np.ndarray
    integral_offset_rad: np.ndarray
    replan_requested: bool
    stop_requested: bool
    diagnostics: str


class SupervisoryFeedbackController:
    """Outer-loop tracking monitor and anti-windup supervisory controller."""

    def __init__(
        self,
        config: FeedbackConfig | None = None,
        *,
        compensation: GravityCompensationFeedforward | None = None,
    ) -> None:
        self.config = config or FeedbackConfig()
        self.compensation = compensation
        self._integral = np.zeros(N_JOINTS, dtype=float)
        self._prev_trim = np.zeros(N_JOINTS, dtype=float)
        self.reset()

    def reset(self, *, preserve_integral: bool = False) -> None:
        if not preserve_integral:
            self._integral = np.zeros(N_JOINTS, dtype=float)
            self._prev_trim = np.zeros(N_JOINTS, dtype=float)
        self._last_timestamp: float | None = None
        self._elevated_since: float | None = None
        self._fault_since: float | None = None
        self._last_error_norm: float | None = None
        self._history: list[FeedbackResponse] = []

    @property
    def history(self) -> tuple[FeedbackResponse, ...]:
        return tuple(self._history)

    def reset_integral(self) -> None:
        self._integral[:] = 0.0
        self._prev_trim[:] = 0.0

    def _classify(
        self, now: float, max_j_err: float, cart_err: float, arm_load_max: float, holding: bool
    ) -> tuple[TrackingStatus, bool, bool, str]:
        cfg = self.config
        elevated = max_j_err > cfg.joint_error_warn_rad or cart_err > cfg.cartesian_error_warn_m
        severe = max_j_err > cfg.joint_error_fault_rad or cart_err > cfg.cartesian_error_fault_m
        unexpected_hold = holding and (max_j_err > cfg.unexpected_move_rad)

        if elevated or severe or unexpected_hold:
            if self._elevated_since is None:
                self._elevated_since = now
            self._fault_since = now if (severe or unexpected_hold) and self._fault_since is None else (
                self._fault_since if (severe or unexpected_hold) else None
            )
        else:
            self._elevated_since = self._fault_since = None

        elev_dur = 0.0 if self._elevated_since is None else (now - self._elevated_since)
        fault_dur = 0.0 if self._fault_since is None else (now - self._fault_since)

        if elevated and arm_load_max >= cfg.saturation_load_ratio:
            stop = severe or elev_dur > cfg.disturbance_window_s
            return (
                TrackingStatus.MOTOR_SATURATION, False, stop,
                f"Arm load proxy {arm_load_max:.2f} >= {cfg.saturation_load_ratio:.2f} with error {np.rad2deg(max_j_err):.2f} deg",
            )
        improving = self._last_error_norm is not None and max_j_err < self._last_error_norm - 1e-3
        if fault_dur >= cfg.persistent_loss_s or (elev_dur >= cfg.persistent_loss_s and not improving) or (severe and fault_dur >= cfg.disturbance_window_s):
            return (
                TrackingStatus.PERSISTENT_POSITION_LOSS, True, True,
                f"Persistent position loss: max_joint_err={np.rad2deg(max_j_err):.2f} deg, cart_err={cart_err*1000:.1f} mm",
            )
        if elevated or unexpected_hold:
            return (
                TrackingStatus.TEMPORARY_DISTURBANCE, elev_dur > cfg.disturbance_window_s, False,
                f"Temporary disturbance: max_joint_err={np.rad2deg(max_j_err):.2f} deg, cart_err={cart_err*1000:.1f} mm",
            )
        return TrackingStatus.NORMAL, False, False, "Tracking within nominal thresholds."

    def _compute_trim(self, e_joint: np.ndarray, status: TrackingStatus, dt: float) -> np.ndarray:
        cfg = self.config
        eff_err = np.where(np.abs(e_joint) > cfg.deadband_rad, e_joint - np.sign(e_joint) * cfg.deadband_rad, 0.0)
        if status not in (TrackingStatus.MOTOR_SATURATION, TrackingStatus.PERSISTENT_POSITION_LOSS):
            ki_gain = np.where((eff_err * self._integral) < 0.0, cfg.ki_outer * cfg.unwind_factor, cfg.ki_outer)
            delta_i = ki_gain * eff_err * dt
            at_cap = np.abs(self._integral) >= cfg.max_correction_rad
            delta_i = np.where(at_cap & ((delta_i * self._integral) > 0.0), 0.0, delta_i)
            self._integral = np.clip(self._integral + delta_i, -cfg.max_correction_rad, cfg.max_correction_rad)

        target_trim = np.clip(cfg.kp_outer * eff_err + self._integral, -cfg.max_correction_rad, cfg.max_correction_rad)
        max_delta = cfg.max_trim_rate_rad_s * dt
        outer_trim = self._prev_trim + np.clip(target_trim - self._prev_trim, -max_delta, max_delta)
        self._prev_trim = outer_trim
        return outer_trim

    def step(
        self,
        q_desired: np.ndarray,
        state: RobotState,
        *,
        qd_desired: np.ndarray | None = None,
        qdd_desired: np.ndarray | None = None,
        x_desired: np.ndarray | None = None,
        tau_ff_nm: np.ndarray | None = None,
        holding: bool = False,
        record_history: bool = True,
    ) -> FeedbackResponse:
        """Compute outer-loop tracking error, supervisory trim, and fault classification."""
        q_des = np.asarray(q_desired, dtype=float).reshape(-1)
        if q_des.shape != (N_JOINTS,) or not np.all(np.isfinite(q_des)):
            raise ValueError(f"Expected {N_JOINTS} finite desired joint angles.")

        q_act = state.q_measured if state.is_valid else state.q_estimated
        e_joint = q_des - q_act
        x_des = forward_kinematics_pose(q_des)[0] if x_desired is None else np.asarray(x_desired, dtype=float).reshape(3)
        x_act = forward_kinematics_pose(q_act)[0] if state.is_valid else state.ee_position_m
        e_cart = x_des - x_act
        cart_err, max_j_err = float(np.linalg.norm(e_cart)), float(np.max(np.abs(e_joint)))

        now = state.timestamp_s
        dt = 1.0 / self.config.loop_hz if self._last_timestamp is None else float(np.clip(now - self._last_timestamp, 1e-4, 0.2))
        self._last_timestamp = now

        if not state.is_valid or state.is_stale:
            self._elevated_since = self._fault_since = None
            resp = FeedbackResponse(
                now, q_des.copy(), q_act.copy(), e_joint, x_des.copy(), x_act.copy(), e_cart,
                cart_err, max_j_err, state.qd_estimated.copy(), state.qdd_estimated.copy(),
                TrackingStatus.COMMUNICATION_FAILURE, q_des.copy(), np.zeros(N_JOINTS), self._integral.copy(),
                False, True, f"Invalid/stale telemetry ({','.join(state.abnormal_flags) or 'comm_loss'})",
            )
            if record_history:
                self._history.append(resp)
            return resp

        arm_load_max = float(np.max(np.abs(state.load_ratio[:N_JOINTS])))
        status, replan, stop, diag = self._classify(now, max_j_err, cart_err, arm_load_max, holding)
        self._last_error_norm = max_j_err

        ff_offset = np.zeros(N_JOINTS, dtype=float)
        if self.compensation is not None and self.compensation.enabled:
            _, ff_offset = self.compensation.compute_offset(
                q_des, qd_desired, qdd_desired, precomputed_torque_nm=tau_ff_nm
            )
        if qd_desired is not None and self.config.velocity_preview_s > 0.0:
            qd_arr = np.asarray(qd_desired, dtype=float).reshape(N_JOINTS)
            ff_offset = ff_offset + np.clip(
                self.config.velocity_preview_s * qd_arr,
                -self.config.max_correction_rad,
                self.config.max_correction_rad,
            )

        outer_trim = self._compute_trim(e_joint, status, dt)
        resp = FeedbackResponse(
            now, q_des.copy(), q_act.copy(), e_joint, x_des.copy(), x_act.copy(), e_cart,
            cart_err, max_j_err, state.qd_estimated.copy(), state.qdd_estimated.copy(),
            status, q_des + ff_offset + outer_trim, ff_offset, self._integral.copy(), replan, stop, diag,
        )
        if record_history:
            self._history.append(resp)
        return resp
