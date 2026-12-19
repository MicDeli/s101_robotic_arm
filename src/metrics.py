"""Phase 11 performance metrics recording and JSON/CSV export."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .dynamics import TorqueFeasibilityResult
from .feedback_controller import FeedbackResponse
from .so101_model import JOINT_LIMITS, JOINT_NAMES, N_JOINTS
from .state_estimator import RobotState


@dataclass(frozen=True)
class RunMetrics:
    """Summary metrics required for reporting."""

    joint_rms_error_rad: float
    cartesian_rms_error_m: float
    max_joint_error_rad: float
    max_cartesian_error_m: float
    execution_time_s: float
    planning_time_s: float
    min_collision_clearance_m: float
    min_joint_limit_margin_rad: float
    estimated_peak_torque_nm: float
    peak_motor_current_ma: float | None
    position_holding_error_m: float
    mean_estimation_latency_ms: float
    mean_comm_latency_ms: float
    replanning_events: int
    safety_interventions: int
    samples: int


@dataclass
class _TraceSample:
    t_s: float
    q_des: np.ndarray
    q_act: np.ndarray
    x_des: np.ndarray
    x_act: np.ndarray
    joint_err_rad: float
    cart_err_m: float
    clearance_m: float
    peak_torque_nm: float
    peak_current_ma: float | None
    est_latency_ms: float
    comm_latency_ms: float
    status: str


class MetricsRecorder:
    """Collects runtime telemetry and exports structured JSON & CSV summaries."""

    def __init__(self, joint_limits: np.ndarray | None = None) -> None:
        self.joint_limits = (
            JOINT_LIMITS.copy() if joint_limits is None else np.asarray(joint_limits, dtype=float)
        )
        self.reset()

    def reset(self) -> None:
        self._samples: list[_TraceSample] = []
        self._planning_time_s = 0.0
        self._min_clearance_m = float("inf")
        self._min_joint_margin_rad = float("inf")
        self._est_peak_torque_nm = 0.0
        self._peak_current_ma: float | None = None
        self._replanning_events = 0
        self._safety_interventions = 0

    def record_plan(self, planning_time_s: float, min_clearance_m: float) -> None:
        self._planning_time_s += float(planning_time_s)
        self._min_clearance_m = min(self._min_clearance_m, float(min_clearance_m))

    def record_replan(self) -> None:
        self._replanning_events += 1

    def record_safety_intervention(self) -> None:
        self._safety_interventions += 1

    def record_tick(
        self,
        t_s: float,
        state: RobotState,
        feedback: FeedbackResponse,
        *,
        clearance_m: float,
        torque: TorqueFeasibilityResult | None = None,
    ) -> None:
        q_act = state.q_estimated
        margin = float(
            np.min(np.minimum(q_act - self.joint_limits[:, 0], self.joint_limits[:, 1] - q_act))
        )
        self._min_joint_margin_rad = min(self._min_joint_margin_rad, margin)
        self._min_clearance_m = min(self._min_clearance_m, float(clearance_m))

        peak_tau = (
            float(np.max(np.abs(torque.estimated_torque_nm)))
            if torque is not None
            else 0.0
        )
        self._est_peak_torque_nm = max(self._est_peak_torque_nm, peak_tau)

        peak_cur: float | None = None
        if state.current_ma is not None:
            finite_c = state.current_ma[np.isfinite(state.current_ma)]
            if finite_c.size > 0:
                peak_cur = float(np.max(np.abs(finite_c)))
                self._peak_current_ma = (
                    peak_cur
                    if self._peak_current_ma is None
                    else max(self._peak_current_ma, peak_cur)
                )

        self._samples.append(
            _TraceSample(
                t_s=float(t_s),
                q_des=feedback.q_desired.copy(),
                q_act=q_act.copy(),
                x_des=feedback.x_desired.copy(),
                x_act=feedback.x_actual.copy(),
                joint_err_rad=float(np.sqrt(np.mean(feedback.e_joint**2))),
                cart_err_m=float(feedback.cartesian_error_m),
                clearance_m=float(clearance_m),
                peak_torque_nm=peak_tau,
                peak_current_ma=peak_cur,
                est_latency_ms=float(state.estimation_latency_ms),
                comm_latency_ms=float(state.comm_latency_ms),
                status=feedback.status.value,
            )
        )

    def finalize(self, *, execution_time_s: float | None = None, hold_error_m: float | None = None) -> RunMetrics:
        if not self._samples:
            return RunMetrics(
                0.0, 0.0, 0.0, 0.0, 0.0, self._planning_time_s,
                0.0 if not np.isfinite(self._min_clearance_m) else self._min_clearance_m,
                0.0 if not np.isfinite(self._min_joint_margin_rad) else self._min_joint_margin_rad,
                self._est_peak_torque_nm, self._peak_current_ma, 0.0, 0.0, 0.0,
                self._replanning_events, self._safety_interventions, 0,
            )

        j_errs = np.array([s.joint_err_rad for s in self._samples], dtype=float)
        c_errs = np.array([s.cart_err_m for s in self._samples], dtype=float)
        max_j = float(max(np.max(np.abs(s.q_des - s.q_act)) for s in self._samples))
        exec_t = (
            float(self._samples[-1].t_s - self._samples[0].t_s)
            if execution_time_s is None
            else float(execution_time_s)
        )
        hold_err = float(self._samples[-1].cart_err_m) if hold_error_m is None else float(hold_error_m)

        return RunMetrics(
            joint_rms_error_rad=float(np.sqrt(np.mean(j_errs**2))),
            cartesian_rms_error_m=float(np.sqrt(np.mean(c_errs**2))),
            max_joint_error_rad=max_j,
            max_cartesian_error_m=float(np.max(c_errs)),
            execution_time_s=exec_t,
            planning_time_s=self._planning_time_s,
            min_collision_clearance_m=float(self._min_clearance_m),
            min_joint_limit_margin_rad=float(self._min_joint_margin_rad),
            estimated_peak_torque_nm=float(self._est_peak_torque_nm),
            peak_motor_current_ma=self._peak_current_ma,
            position_holding_error_m=hold_err,
            mean_estimation_latency_ms=float(np.mean([s.est_latency_ms for s in self._samples])),
            mean_comm_latency_ms=float(np.mean([s.comm_latency_ms for s in self._samples])),
            replanning_events=self._replanning_events,
            safety_interventions=self._safety_interventions,
            samples=len(self._samples),
        )

    def save_json(
        self, path: str | Path, *, extra: dict[str, Any] | None = None, metrics: RunMetrics | None = None
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        summary = asdict(metrics or self.finalize())
        if extra:
            summary["details"] = extra
        out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return out

    def save_csv(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        header = (
            ["t_s"]
            + [f"q_des_{n}" for n in JOINT_NAMES]
            + [f"q_act_{n}" for n in JOINT_NAMES]
            + ["x_des_m", "y_des_m", "z_des_m", "x_act_m", "y_act_m", "z_act_m"]
            + [
                "joint_rms_err_rad",
                "cart_err_m",
                "clearance_m",
                "peak_torque_nm",
                "peak_current_ma",
                "est_latency_ms",
                "comm_latency_ms",
                "status",
            ]
        )
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(header)
            for s in self._samples:
                writer.writerow(
                    [f"{s.t_s:.4f}"]
                    + [f"{v:.6f}" for v in s.q_des[:N_JOINTS]]
                    + [f"{v:.6f}" for v in s.q_act[:N_JOINTS]]
                    + [f"{v:.6f}" for v in s.x_des]
                    + [f"{v:.6f}" for v in s.x_act]
                    + [
                        f"{s.joint_err_rad:.6f}",
                        f"{s.cart_err_m:.6f}",
                        f"{s.clearance_m:.6f}",
                        f"{s.peak_torque_nm:.4f}",
                        "" if s.peak_current_ma is None else f"{s.peak_current_ma:.1f}",
                        f"{s.est_latency_ms:.3f}",
                        f"{s.comm_latency_ms:.3f}",
                        s.status,
                    ]
                )
        return out
