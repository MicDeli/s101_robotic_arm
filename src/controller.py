"""Central orchestration layer integrating all SO-101 control subsystems.

Supports four execution modes:
- A: Direct joint-space movement (``move_joints_direct``)
- B: Collision-free joint-space movement via RRT* (``move_joints_rrt``)
- C: Cartesian movement using IK and collision checking (``move_cartesian``)
- D: Interactive command execution (``execute_interactive_command``)
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from .collision import CollisionChecker
from .compensation import GravityCompensationFeedforward
from .config import RobotSystemConfig
from .dynamics import SO101Dynamics
from .executor import run_trajectory_loop
from .feedback_controller import SupervisoryFeedbackController
from .interactive_cli import dispatch_interactive_command
from .inverse_kinematics import inverse_kinematics
from .metrics import MetricsRecorder, RunMetrics
from .rrt_star import RRTStarPlanner
from .safety import SafetyManager
from .so101_model import JOINT_LIMITS, N_JOINTS
from .state_estimator import RawServoTelemetry, RobotState, StateEstimator
from .trajectory import Trajectory, TrajectoryGenerator


class RobotBackend(Protocol):
    """Hardware or simulation backend interface injected into RobotController."""

    def read_telemetry(self) -> RawServoTelemetry: ...
    def send_joint_command(self, q_rad: np.ndarray) -> None: ...
    def set_gripper(self, value: float) -> None: ...
    def ensure_torque_enabled(self) -> None: ...
    def is_torque_enabled(self) -> bool: ...
    def disable_torque(self) -> None: ...
    def disconnect(self, disable_torque: bool = False) -> None: ...


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of a planned motion or interactive command."""

    success: bool
    mode: str
    message: str
    metrics: RunMetrics | None = None
    trajectory: Trajectory | None = None
    final_state: RobotState | None = None
    cancelled: bool = False
    faulted: bool = False


class RobotController:
    """Dependency-injected supervisory controller for the SO-101 manipulator."""

    def __init__(
        self,
        backend: RobotBackend,
        config: RobotSystemConfig | None = None,
        *,
        dynamics: SO101Dynamics | None = None,
        collision: CollisionChecker | None = None,
        planner: RRTStarPlanner | None = None,
        trajectory_gen: TrajectoryGenerator | None = None,
        estimator: StateEstimator | None = None,
        feedback: SupervisoryFeedbackController | None = None,
        safety: SafetyManager | None = None,
        compensation: GravityCompensationFeedforward | None = None,
        metrics: MetricsRecorder | None = None,
        joint_limits: np.ndarray | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
        realtime: bool = True,
    ) -> None:
        self.backend = backend
        self.config = config or RobotSystemConfig()
        self.joint_limits = (
            JOINT_LIMITS.copy() if joint_limits is None else np.asarray(joint_limits, dtype=float)
        )
        self.dynamics = dynamics or SO101Dynamics(self.config.dynamics)
        self.collision = collision or CollisionChecker(self.config.collision)
        self.planner = planner or RRTStarPlanner(
            self.collision, self.config.planner, dynamics=self.dynamics, joint_limits=self.joint_limits
        )
        self.trajectory_gen = trajectory_gen or TrajectoryGenerator(
            self.config.trajectory,
            dynamics=self.dynamics,
            collision_checker=self.collision,
            joint_limits=self.joint_limits,
        )
        self.estimator = estimator or StateEstimator(self.config.estimator)
        self.compensation = compensation
        self.feedback = feedback or SupervisoryFeedbackController(
            self.config.feedback, compensation=self.compensation
        )
        self.safety = safety or SafetyManager(
            self.config.safety,
            collision_checker=self.collision,
            dynamics=self.dynamics,
            joint_limits=self.joint_limits,
        )
        self.metrics = metrics or MetricsRecorder(joint_limits=self.joint_limits)
        self._clock = clock
        self._sleep = sleep
        self._realtime = realtime
        self._speed_scale = 1.0
        self._active_cancel = threading.Event()

    def cancel(self) -> None:
        """Signal non-blocking cancellation of any active planning or trajectory loop."""
        self._active_cancel.set()

    def read_state(self) -> RobotState:
        """Poll backend telemetry and update the state estimator."""
        tel = self.backend.read_telemetry()
        return self.estimator.update(tel, now_s=tel.timestamp_s)

    def _check_ready(self, state: RobotState) -> tuple[bool, str]:
        if self.safety.is_faulted:
            return False, f"Controller is fault-locked ({'; '.join(self.safety.active_faults)}). Run RECOVER first."
        if not state.is_valid:
            return False, f"Invalid state telemetry ({', '.join(state.abnormal_flags)})."
        return True, "OK"

    def _validate_and_execute(
        self,
        traj: Trajectory,
        *,
        mode: str,
        t_plan0: float,
        cancel: threading.Event,
        hold_s: float,
        reject_prefix: str = "Safety rejected",
    ) -> ExecutionResult:
        val = self.safety.validate_trajectory(traj)
        self.metrics.record_plan(time.perf_counter() - t_plan0, val.min_clearance_m)
        if not val.safe:
            return ExecutionResult(False, mode, f"{reject_prefix}: {'; '.join(val.reasons)}", trajectory=traj)
        return self.execute_trajectory(traj, mode=mode, cancel_event=cancel, hold_s=hold_s)

    def move_joints_direct(
        self, q_goal: np.ndarray, *, cancel_event: threading.Event | None = None, hold_s: float = 0.25
    ) -> ExecutionResult:
        """Mode A: Direct joint-space movement with full safety & collision checks."""
        t_plan0 = time.perf_counter()
        cancel = cancel_event or self._active_cancel
        cancel.clear()
        state = self.read_state()
        ok, msg = self._check_ready(state)
        if not ok:
            return ExecutionResult(False, "mode_a_direct", msg, final_state=state, faulted=self.safety.is_faulted)

        goal = np.asarray(q_goal, dtype=float).reshape(N_JOINTS)
        self.metrics.reset()
        try:
            traj = self.trajectory_gen.from_joint_path(
                np.vstack([state.q_estimated, goal]),
                speed_scale=self._speed_scale,
                cancel_event=cancel,
                metadata={"mode": "A_direct_joint"},
            )
        except InterruptedError:
            return ExecutionResult(False, "mode_a_direct", "Cancelled during planning.", cancelled=True)
        except ValueError as exc:
            return ExecutionResult(False, "mode_a_direct", f"Rejected: {exc}", final_state=state)
        return self._validate_and_execute(traj, mode="mode_a_direct", t_plan0=t_plan0, cancel=cancel, hold_s=hold_s)

    def move_joints_rrt(
        self, q_goal: np.ndarray, *, cancel_event: threading.Event | None = None, hold_s: float = 0.25
    ) -> ExecutionResult:
        """Mode B: Collision-free joint-space movement planned via 5D RRT*."""
        t_plan0 = time.perf_counter()
        cancel = cancel_event or self._active_cancel
        cancel.clear()
        state = self.read_state()
        ok, msg = self._check_ready(state)
        if not ok:
            return ExecutionResult(False, "mode_b_rrt", msg, final_state=state, faulted=self.safety.is_faulted)

        goal = np.asarray(q_goal, dtype=float).reshape(N_JOINTS)
        self.metrics.reset()
        plan = self.planner.plan(state.q_estimated, goal, cancel_event=cancel)
        if not plan.success:
            return ExecutionResult(
                False, "mode_b_rrt", f"RRT* failed: {plan.reason}", final_state=state, cancelled=plan.cancelled
            )
        try:
            traj = self.trajectory_gen.from_joint_path(
                plan.path,
                speed_scale=self._speed_scale,
                cancel_event=cancel,
                metadata={"mode": "B_rrt_star", "rrt_cost": plan.cost, "rrt_iters": plan.iterations},
            )
        except InterruptedError:
            return ExecutionResult(False, "mode_b_rrt", "Cancelled during trajectory timing.", cancelled=True)
        except ValueError as exc:
            return ExecutionResult(False, "mode_b_rrt", f"Trajectory rejected: {exc}", final_state=state)
        return self._validate_and_execute(traj, mode="mode_b_rrt", t_plan0=t_plan0, cancel=cancel, hold_s=hold_s)

    def move_cartesian(
        self,
        target_xyz: np.ndarray,
        *,
        use_rrt_fallback: bool = True,
        cancel_event: threading.Event | None = None,
        hold_s: float = 0.25,
    ) -> ExecutionResult:
        """Mode C: Cartesian movement using IK and collision checking (with optional RRT* fallback)."""
        t_plan0 = time.perf_counter()
        cancel = cancel_event or self._active_cancel
        cancel.clear()

        target = np.asarray(target_xyz, dtype=float).reshape(3)
        ws_ok, ws_msg = self.safety.check_workspace_point(target)
        if not ws_ok:
            return ExecutionResult(False, "mode_c_cartesian", f"Workspace rejected: {ws_msg}")

        state = self.read_state()
        ok, msg = self._check_ready(state)
        if not ok:
            return ExecutionResult(False, "mode_c_cartesian", msg, final_state=state, faulted=self.safety.is_faulted)

        self.metrics.reset()
        try:
            traj = self.trajectory_gen.from_cartesian_waypoints(
                target[None, :],
                state.q_estimated,
                speed_scale=self._speed_scale,
                cancel_event=cancel,
                metadata={"mode": "C_cartesian_ik"},
            )
            val = self.safety.validate_trajectory(traj)
            if val.safe:
                self.metrics.record_plan(time.perf_counter() - t_plan0, val.min_clearance_m)
                return self.execute_trajectory(traj, mode="mode_c_cartesian", cancel_event=cancel, hold_s=hold_s)
            direct_err = "; ".join(val.reasons)
        except InterruptedError:
            return ExecutionResult(False, "mode_c_cartesian", "Cancelled during Cartesian planning.", cancelled=True)
        except ValueError as exc:
            direct_err = str(exc)

        if not use_rrt_fallback:
            return ExecutionResult(False, "mode_c_cartesian", f"Cartesian path rejected: {direct_err}", final_state=state)

        ik = inverse_kinematics(target, state.q_estimated, joint_limits=self.joint_limits)
        if not ik.converged:
            return ExecutionResult(
                False,
                "mode_c_cartesian",
                f"Direct Cartesian failed ({direct_err}) and IK did not converge (residual {ik.position_error*1000:.2f} mm).",
                final_state=state,
            )
        in_lims = bool(
            np.all(ik.q >= self.joint_limits[:, 0]) and np.all(ik.q <= self.joint_limits[:, 1])
        )
        if in_lims and self.collision.is_edge_valid(state.q_estimated, ik.q):
            fb_path = np.vstack([state.q_estimated, ik.q])
            fb_mode = "C_cartesian_direct_joint_fallback"
        else:
            plan = self.planner.plan(state.q_estimated, ik.q, cancel_event=cancel)
            if not plan.success:
                return ExecutionResult(
                    False,
                    "mode_c_cartesian",
                    f"Direct Cartesian failed ({direct_err}) and RRT* fallback failed ({plan.reason}).",
                    final_state=state,
                    cancelled=plan.cancelled,
                )
            fb_path = plan.path
            fb_mode = "C_cartesian_rrt_fallback"
        try:
            traj = self.trajectory_gen.from_joint_path(
                fb_path,
                speed_scale=self._speed_scale,
                cancel_event=cancel,
                metadata={"mode": fb_mode},
            )
        except (InterruptedError, ValueError) as exc:
            return ExecutionResult(False, "mode_c_cartesian", f"RRT* fallback rejected: {exc}", final_state=state)
        return self._validate_and_execute(
            traj, mode="mode_c_cartesian", t_plan0=t_plan0, cancel=cancel, hold_s=hold_s,
            reject_prefix="Safety rejected fallback",
        )

    def execute_trajectory(
        self,
        trajectory: Trajectory,
        *,
        mode: str = "trajectory",
        cancel_event: threading.Event | None = None,
        hold_s: float = 0.25,
        allow_replan: bool = True,
    ) -> ExecutionResult:
        """Execute a validated trajectory under supervisory feedback and safety monitoring."""
        return run_trajectory_loop(
            self, trajectory, mode=mode, cancel_event=cancel_event, hold_s=hold_s, allow_replan=allow_replan
        )

    def execute_interactive_command(self, line: str) -> ExecutionResult | None:
        """Mode D: Parse & immediately execute an interactive command (returns None on EXIT)."""
        return dispatch_interactive_command(self, line)
