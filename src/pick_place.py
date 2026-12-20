"""Floor-only top-down pick-and-place planner and runner built on RobotController."""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

import numpy as np

from .collision import CollisionChecker
from .controller import ExecutionResult, RobotController
from .forward_kinematics import forward_kinematics
from .inverse_kinematics import inverse_kinematics
from .jacobian import geometric_jacobian
from .so101_model import JOINT_LIMITS, JOINT_NAMES, N_JOINTS, START_Q
from .teach_program import TaughtPoint, TeachProgram

StepCallback = Callable[[str], None]


def resolve_safe_joint_target(
    q_goal: np.ndarray,
    collision: CollisionChecker,
    joint_limits: np.ndarray = JOINT_LIMITS,
    fallback_q: np.ndarray = START_Q,
) -> tuple[np.ndarray, bool]:
    """Return a collision-free target inside ``joint_limits``, relaxing toward ``fallback_q`` if needed."""
    lo, hi = joint_limits[:, 0], joint_limits[:, 1]
    q_clipped = np.clip(np.asarray(q_goal, dtype=float).reshape(N_JOINTS), lo + 1e-3, hi - 1e-3)
    if collision.is_valid(q_clipped):
        return q_clipped, False

    q_fb = np.clip(np.asarray(fallback_q, dtype=float).reshape(N_JOINTS), lo + 1e-3, hi - 1e-3)
    for alpha in np.linspace(0.05, 1.0, 20):
        q_cand = np.clip((1.0 - float(alpha)) * q_clipped + float(alpha) * q_fb, lo + 1e-3, hi - 1e-3)
        if collision.is_valid(q_cand):
            return q_cand, True
    return q_fb, True


def _in_limits(q: np.ndarray, joint_limits: np.ndarray) -> bool:
    return bool(np.all(q >= joint_limits[:, 0] - 1e-6) and np.all(q <= joint_limits[:, 1] + 1e-6))


def _valid_above(
    q_cand: np.ndarray,
    z_target: float,
    collision: CollisionChecker,
    joint_limits: np.ndarray,
) -> float | None:
    """Return actual upward clearance [m] if ``q_cand`` is legal, safe, and higher than target."""
    if not _in_limits(q_cand, joint_limits) or not np.all(np.isfinite(q_cand)):
        return None
    if not collision.is_valid(q_cand):
        return None
    dz = float(forward_kinematics(q_cand)[2, 3]) - z_target
    return dz if dz > 0.008 else None


def _solve_vertical_ik_step(
    p_target: np.ndarray,
    pitch_target: float,
    roll_target: float,
    q_seed: np.ndarray,
    joint_limits: np.ndarray,
    *,
    max_iter: int = 100,
) -> tuple[np.ndarray, bool]:
    """Exact 3D position IK with active-set nullspace projection preserving gripper pitch & roll."""
    # Inset working bounds slightly (0.17 deg) so blended cubic splines never overshoot limits.
    lo4 = joint_limits[:4, 0] + 0.003
    hi4 = joint_limits[:4, 1] - 0.003
    q = np.clip(np.asarray(q_seed, dtype=float).reshape(N_JOINTS).copy(), joint_limits[:, 0] + 1e-3, joint_limits[:, 1] - 1e-3)
    q[4] = float(np.clip(roll_target, joint_limits[4, 0], joint_limits[4, 1]))
    eye3 = np.eye(3, dtype=float)
    eye4 = np.eye(4, dtype=float)

    for _ in range(max_iter):
        ep = p_target - forward_kinematics(q)[:3, 3]
        pe = float(np.linalg.norm(ep))
        epitch = pitch_target - float(q[1] + q[2] + q[3])
        J_pos = geometric_jacobian(q)[:3, :4]
        J_pinv = J_pos.T @ np.linalg.solve(J_pos @ J_pos.T + 1e-6 * eye3, eye3)
        dq_pos = J_pinv @ ep

        N = eye4 - J_pinv @ J_pos
        dq_null = 0.6 * (N @ np.array([0.0, epitch, epitch, epitch], dtype=float))
        # Soft-barrier taper near limits (0.10 rad ~ 6 deg) avoids sharp jerk/acc kinks.
        scale = 1.0
        for j in range(4):
            if dq_null[j] > 1e-6:
                scale = min(scale, max(0.0, float(hi4[j] - q[j]) / 0.10))
            elif dq_null[j] < -1e-6:
                scale = min(scale, max(0.0, float(q[j] - lo4[j]) / 0.10))
        dq_null *= scale

        at_lo = (q[:4] <= lo4 + 1e-4) & (dq_pos < 0.0)
        at_hi = (q[:4] >= hi4 - 1e-4) & (dq_pos > 0.0)
        if np.any(at_lo | at_hi):
            free = ~(at_lo | at_hi)
            if int(np.sum(free)) >= 3:
                Jf = J_pos[:, free]
                dq = np.zeros(4, dtype=float)
                dq[free] = Jf.T @ np.linalg.solve(Jf @ Jf.T + 1e-6 * eye3, ep)
            else:
                dq = dq_pos
        else:
            dq = dq_pos + dq_null

        n = float(np.linalg.norm(dq))
        if n > 0.15:
            dq *= 0.15 / n
        q_next = np.clip(q[:4] + dq, lo4, hi4)
        step = float(np.linalg.norm(q_next - q[:4]))
        q[:4] = q_next
        if pe < 3e-4 and step < 1e-4:
            break

    pe_final = float(np.linalg.norm(p_target - forward_kinematics(q)[:3, 3]))
    return q, pe_final <= 2e-3


def compute_above_pose(
    q_target: np.ndarray,
    clearance_m: float,
    collision: CollisionChecker,
    joint_limits: np.ndarray = JOINT_LIMITS,
) -> tuple[np.ndarray, float, str]:
    """Compute a guaranteed collision-free upward clearance pose above ``q_target``.

    Marches strictly vertically upward using active-set nullspace pitch preservation
    first (keeping jaws aligned over the object and XY drift near zero), then falls
    back to 6D pose IK, position IK, radial-inward dome IK, and joint-space lift —
    always respecting the active robot ``joint_limits``.
    """
    q0 = np.asarray(q_target, dtype=float).reshape(N_JOINTS)
    t_target = forward_kinematics(q0)
    p_target = t_target[:3, 3].copy()
    z_target = float(p_target[2])
    pitch_target = float(q0[1] + q0[2] + q0[3])
    roll_target = float(q0[4])

    # 1. Step-by-step vertical pitch-preserving march upward from q_target (~10 mm steps).
    n_steps = max(4, int(np.ceil(float(clearance_m) / 0.010)))
    q_prev = q0.copy()
    best_march: tuple[np.ndarray, float] | None = None
    full_ok = True
    for s in np.linspace(0.0, 1.0, n_steps + 1)[1:]:
        p_k = p_target + np.array([0.0, 0.0, float(s) * float(clearance_m)], dtype=float)
        qk, ok = _solve_vertical_ik_step(p_k, pitch_target, roll_target, q_prev, joint_limits)
        if not ok or float(np.max(np.abs(qk - q_prev))) > 0.35:
            full_ok = False
            break
        if not _in_limits(qk, joint_limits) or not np.all(np.isfinite(qk)) or not collision.is_valid(qk):
            full_ok = False
            break
        dz = float(forward_kinematics(qk)[2, 3]) - z_target
        if dz <= 0.001:
            full_ok = False
            break
        q_prev = qk
        best_march = (qk.copy(), dz)
    if full_ok and best_march is not None and best_march[1] > 0.008:
        return best_march[0], best_march[1], "vertical_pitch_ik"
    if best_march is not None and best_march[1] >= max(0.012, 0.55 * float(clearance_m)):
        return best_march[0], best_march[1], "vertical_pitch_ik_partial"

    # 2. Full 6D pose IK / 3D position IK fallbacks using active joint_limits.
    for scale in (1.0, 0.75, 0.55, 0.35, 0.20):
        h = max(0.012, float(clearance_m) * scale)
        p_above = p_target + np.array([0.0, 0.0, h], dtype=float)
        t_above = t_target.copy()
        t_above[:3, 3] = p_above

        sol_pose = inverse_kinematics(
            t_above, q0, position_tol=3e-3, orientation_tol=0.20, joint_limits=joint_limits
        )
        if sol_pose.converged:
            dz = _valid_above(sol_pose.q, z_target, collision, joint_limits)
            if dz is not None:
                return sol_pose.q.copy(), dz, "pose_ik"

        sol_pos = inverse_kinematics(p_above, q0, position_tol=2e-3, joint_limits=joint_limits)
        if sol_pos.converged:
            q_cand = sol_pos.q.copy()
            q_cand[4] = q0[4]
            dz = _valid_above(q_cand, z_target, collision, joint_limits)
            if dz is not None:
                return q_cand, dz, "position_ik"
            dz = _valid_above(sol_pos.q, z_target, collision, joint_limits)
            if dz is not None:
                return sol_pos.q.copy(), dz, "position_ik_free_roll"

    # Outer-dome fallback: nudge slightly inward radially while lifting in +z.
    xy_norm = float(np.linalg.norm(p_target[:2]))
    r_hat = np.array([p_target[0] / xy_norm, p_target[1] / xy_norm, 0.0]) if xy_norm > 1e-4 else np.zeros(3)
    for radial_in in (0.025, 0.045):
        for h in (float(clearance_m), 0.05, 0.03, 0.015):
            p_in = p_target - radial_in * r_hat + np.array([0.0, 0.0, h])
            sol = inverse_kinematics(p_in, q0, position_tol=3e-3, joint_limits=joint_limits)
            if sol.converged:
                q_cand = sol.q.copy()
                q_cand[4] = q0[4]
                dz = _valid_above(q_cand, z_target, collision, joint_limits)
                if dz is not None:
                    return q_cand, dz, "dome_inward_ik"

    # Direct joint-space lift fallback (handles extreme overhead poses near singularities).
    lo, hi = joint_limits[:, 0], joint_limits[:, 1]
    for d_lift in (0.18, 0.30, 0.45, -0.18, -0.30, -0.45):
        for d_elbow in (0.0, 0.20, -0.20):
            q_lift = q0.copy()
            q_lift[1] = float(np.clip(q0[1] - d_lift, lo[1], hi[1]))
            q_lift[2] = float(np.clip(q0[2] + d_elbow, lo[2], hi[2]))
            q_lift[3] = float(np.clip(q0[3] + 0.5 * (d_lift - d_elbow), lo[3], hi[3]))
            dz = _valid_above(q_lift, z_target, collision, joint_limits)
            if dz is not None:
                return q_lift, dz, "joint_lift_fallback"

    raise ValueError(f"Could not find a collision-free upward clearance pose above {np.round(p_target * 1000, 1)}.")


def build_vertical_path(
    q_start: np.ndarray,
    q_end: np.ndarray,
    *,
    n_steps: int = 6,
    joint_limits: np.ndarray = JOINT_LIMITS,
    lock_pitch_to: str = "end",
) -> np.ndarray:
    """Build a straight-line vertical pitch-preserving path pinning exact ``q_start`` and ``q_end``.

    When ``lock_pitch_to="end"`` (descent), marches backward from ``q_end`` so the bottom
    of the approach aligns directly to the grasp pose with zero discontinuity.
    When ``lock_pitch_to="start"`` (lift), marches forward from ``q_start`` so the jaws
    depart straight upward from the object without tilting sideways or dipping.
    """
    lo, hi = joint_limits[:, 0], joint_limits[:, 1]
    qa = np.clip(np.asarray(q_start, dtype=float).reshape(N_JOINTS), lo + 1e-4, hi - 1e-4)
    qb = np.clip(np.asarray(q_end, dtype=float).reshape(N_JOINTS), lo + 1e-4, hi - 1e-4)
    if float(np.max(np.abs(qb - qa))) < 1e-5:
        return np.vstack([qa, qb])

    p_a = forward_kinematics(qa)[:3, 3]
    p_b = forward_kinematics(qb)[:3, 3]
    steps = max(2, int(n_steps))

    if lock_pitch_to == "end":
        q_anchor, q_far = qb, qa
        p_anchor, p_far = p_b, p_a
    else:
        q_anchor, q_far = qa, qb
        p_anchor, p_far = p_a, p_b

    pitch_ref = float(q_anchor[1] + q_anchor[2] + q_anchor[3])
    roll_ref = float(q_anchor[4])

    knots = [q_anchor.copy()]
    for s in np.linspace(0.0, 1.0, steps + 1)[1:-1]:
        p_k = (1.0 - float(s)) * p_anchor + float(s) * p_far
        q_k, ok = _solve_vertical_ik_step(p_k, pitch_ref, roll_ref, knots[-1], joint_limits)
        if not ok or not _in_limits(q_k, joint_limits):
            return np.vstack([qa, qb])
        if float(np.max(np.abs(q_k - knots[-1]))) > 0.40:
            return np.vstack([qa, qb])
        knots.append(q_k)

    knots.append(q_far.copy())
    if lock_pitch_to == "end":
        knots.reverse()
    return np.asarray(knots, dtype=float)


class PickPlaceRunner:
    """Orchestrates floor-safe top-down Pick & Drop sequences on a RobotController."""

    def __init__(self, controller: RobotController) -> None:
        self.ctrl = controller

    def _apply_floor_only(self, floor_z_m: float) -> None:
        self.ctrl.collision.clear_obstacles()
        self.ctrl.collision.config.table_z_m = float(floor_z_m)
        self.ctrl.safety.config.workspace_z_min_m = float(floor_z_m) + 0.002

    def _set_gripper_safe(self, value: float, *, strength_pct: float | None = None) -> None:
        try:
            self.ctrl.backend.set_gripper(value, strength_pct=strength_pct)  # type: ignore[call-arg]
        except TypeError:
            self.ctrl.backend.set_gripper(value)

    def _wait(self, seconds: float, cancel: threading.Event) -> bool:
        if seconds <= 0.0:
            return not cancel.is_set()
        if not self.ctrl._realtime:
            return not cancel.is_set()
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            if cancel.is_set():
                return False
            time.sleep(min(0.05, end - time.perf_counter()))
        return True

    def plan_floor_safe_transit(
        self, q_start: np.ndarray, q_goal: np.ndarray, *, cancel_event: threading.Event | None = None
    ) -> np.ndarray:
        """Plan a floor-safe joint path between any two configurations in the workspace."""
        lo, hi = self.ctrl.joint_limits[:, 0], self.ctrl.joint_limits[:, 1]
        qa = np.asarray(q_start, dtype=float).reshape(N_JOINTS).copy()
        qb = np.asarray(q_goal, dtype=float).reshape(N_JOINTS).copy()

        # Gently clamp boundary noise (<= 1.5 deg) so encoder jitter doesn't falsely trip limits.
        qa = np.where((qa < lo) & (qa >= lo - 0.026), lo + 1e-3, qa)
        qa = np.where((qa > hi) & (qa <= hi + 0.026), hi - 1e-3, qa)
        qb = np.where((qb < lo) & (qb >= lo - 0.026), lo + 1e-3, qb)
        qb = np.where((qb > hi) & (qb <= hi + 0.026), hi - 1e-3, qb)

        if float(np.max(np.abs(qb - qa))) < 1e-4:
            return np.vstack([qa, qb])
        col = self.ctrl.collision
        if col.is_edge_valid(qa, qb):
            return np.vstack([qa, qb])

        q_mid = 0.5 * (qa + qb)
        q_mid[1] = min(float(qa[1]), float(qb[1]), -0.45)
        q_mid[2] = max(float(qa[2]), float(qb[2]), 0.55)
        q_mid = np.clip(q_mid, lo, hi)
        if col.is_edge_valid(qa, q_mid) and col.is_edge_valid(q_mid, qb):
            return np.vstack([qa, q_mid, qb])

        plan = self.ctrl.planner.plan(qa, qb, cancel_event=cancel_event)
        if not plan.success:
            bad = []
            for label, vec in (("start", qa), ("goal", qb)):
                for j, name in enumerate(JOINT_NAMES):
                    if vec[j] < lo[j] - 1e-6 or vec[j] > hi[j] + 1e-6:
                        bad.append(
                            f"{label} {name}={np.rad2deg(vec[j]):.1f}° "
                            f"(limit [{np.rad2deg(lo[j]):.1f}°, {np.rad2deg(hi[j]):.1f}°])"
                        )
            detail = f" [{'; '.join(bad)}]" if bad else ""
            raise ValueError(f"Floor-safe transit planning failed: {plan.reason}{detail}")
        return plan.path

    def _run_path(
        self,
        path: np.ndarray,
        *,
        mode: str,
        speed_scale: float,
        cancel: threading.Event,
        min_z_m: float | None = None,
        hold_s: float = 0.06,
        reset_integral: bool = False,
    ) -> ExecutionResult:
        if len(path) < 2 or float(np.max(np.abs(path[-1] - path[0]))) < 1e-4:
            return ExecutionResult(True, mode, "Already at target.", final_state=self.ctrl.read_state())
        if reset_integral:
            self.ctrl.feedback.reset_integral()
        traj = self.ctrl.trajectory_gen.from_joint_path(
            path, speed_scale=speed_scale, cancel_event=cancel, metadata={"mode": mode}
        )
        if min_z_m is not None and float(np.min(traj.cartesian_positions[:, 2])) < min_z_m - 0.0005:
            # Regenerate without cubic-spline blending so Z never dips below the target/table.
            traj = self.ctrl.trajectory_gen.from_joint_path(
                path,
                speed_scale=speed_scale,
                blend_waypoints=False,
                cancel_event=cancel,
                metadata={"mode": mode, "z_monotone_guard": True},
            )
        val = self.ctrl.safety.validate_trajectory(traj)
        if not val.safe:
            return ExecutionResult(False, mode, f"Safety rejected: {'; '.join(val.reasons)}", trajectory=traj)
        return self.ctrl.execute_trajectory(traj, mode=mode, cancel_event=cancel, hold_s=hold_s, allow_replan=False)

    def preview_program(self, program: TeachProgram) -> dict[str, Any]:
        """Validate every taught point offline (clearance, floor safety, torque feasibility)."""
        self._apply_floor_only(program.floor_z_m)
        items: list[dict[str, Any]] = []
        ready = True
        lo, hi = self.ctrl.joint_limits[:, 0], self.ctrl.joint_limits[:, 1]
        for pt in program.points:
            q = np.clip(np.asarray(pt.q_rad, dtype=float), lo + 1e-3, hi - 1e-3)
            col_rep = self.ctrl.collision.check_configuration(q)
            feas = self.ctrl.dynamics.check_torque_feasibility(q)
            above_ok, dz_m, strategy = True, 0.0, "direct"
            err = ""
            if pt.kind in ("pick", "drop"):
                try:
                    _, dz_m, strategy = compute_above_pose(q, pt.clearance_m, self.ctrl.collision, self.ctrl.joint_limits)
                except ValueError as exc:
                    above_ok, strategy, err = False, "failed", str(exc)
            ok = above_ok and not col_rep.in_collision and feas.feasible
            ready = ready and ok
            items.append({
                "id": pt.id,
                "name": pt.name,
                "kind": pt.kind,
                "ok": ok,
                "above_ok": above_ok,
                "clearance_mm": round(dz_m * 1000.0, 1),
                "floor_clearance_mm": round(col_rep.min_clearance_m * 1000.0, 1),
                "strategy": strategy,
                "torque_ok": bool(feas.feasible),
                "peak_torque_nm": round(float(np.max(np.abs(feas.estimated_torque_nm))), 3),
                "error": err,
            })
        return {"ready": ready, "points": items, "floor_z_m": program.floor_z_m}

    def execute_point(
        self,
        point: TaughtPoint,
        *,
        speed_scale: float = 0.85,
        floor_z_m: float = 0.0,
        cancel_event: threading.Event | None = None,
        on_step: StepCallback | None = None,
    ) -> ExecutionResult:
        """Execute a single taught point with top-down approach/retreat for pick & drop."""
        cancel = cancel_event or self.ctrl._active_cancel
        log = on_step or (lambda _msg: None)
        self._apply_floor_only(floor_z_m)
        state = self.ctrl.read_state()
        ok, msg = self.ctrl._check_ready(state)
        if not ok:
            return ExecutionResult(False, f"teach_{point.kind}", msg, final_state=state, faulted=self.ctrl.safety.is_faulted)

        lo, hi = self.ctrl.joint_limits[:, 0], self.ctrl.joint_limits[:, 1]
        q_target = np.clip(np.asarray(point.q_rad, dtype=float), lo + 1e-3, hi - 1e-3)
        if point.kind in ("waypoint", "base"):
            log(f"Moving to {point.name} ({point.kind})...")
            path = self.plan_floor_safe_transit(state.q_estimated, q_target, cancel_event=cancel)
            return self._run_path(path, mode=f"teach_{point.kind}", speed_scale=speed_scale, cancel=cancel)

        q_above, dz_m, strategy = compute_above_pose(q_target, point.clearance_m, self.ctrl.collision, self.ctrl.joint_limits)
        log(f"{point.name}: planning top-down {point.kind} (+{dz_m*1000:.0f} mm clearance, {strategy})")

        if point.kind == "pick":
            log(f"{point.name}: opening gripper to {point.open_pct:.0f}%")
            self._set_gripper_safe(point.open_pct, strength_pct=50.0)
            if not self._wait(0.25, cancel):
                return ExecutionResult(False, "teach_pick", "Cancelled before transit.", cancelled=True)
            # Re-seed estimator after gripper dwell so velocity doesn't extrapolate past limits.
            self.ctrl.estimator.reset()
            self.ctrl.read_state()

        log(f"{point.name}: transiting above target")
        transit = self.plan_floor_safe_transit(self.ctrl.read_state().q_estimated, q_above, cancel_event=cancel)
        res = self._run_path(transit, mode=f"teach_{point.kind}_transit", speed_scale=speed_scale, cancel=cancel)
        if not res.success:
            return res

        log(f"{point.name}: descending vertically to target")
        q_cur_desc = self.ctrl.read_state().q_estimated
        min_z_desc = min(
            float(forward_kinematics(q_cur_desc)[2, 3]),
            float(forward_kinematics(q_target)[2, 3]),
        )
        down_path = build_vertical_path(
            q_cur_desc, q_target, joint_limits=self.ctrl.joint_limits, lock_pitch_to="end"
        )
        res = self._run_path(
            down_path,
            mode=f"teach_{point.kind}_descend",
            speed_scale=max(0.55, 1.0 * speed_scale),
            cancel=cancel,
            min_z_m=min_z_desc,
            hold_s=0.06,
            reset_integral=True,
        )
        if not res.success:
            return res

        if point.kind == "pick":
            log(f"{point.name}: gripping to {point.gripper_pct:.0f}% at {point.grip_strength_pct:.0f}% strength")
            self._set_gripper_safe(point.gripper_pct, strength_pct=point.grip_strength_pct)
        else:
            log(f"{point.name}: releasing object (open {point.open_pct:.0f}%)")
            self._set_gripper_safe(point.open_pct, strength_pct=50.0)

        if not self._wait(point.dwell_s, cancel):
            return ExecutionResult(False, f"teach_{point.kind}", "Cancelled during gripper dwell.", cancelled=True)
        self.ctrl.estimator.reset()
        q_cur_lift = self.ctrl.read_state().q_estimated

        log(f"{point.name}: lifting vertically (+{dz_m*1000:.0f} mm clearance)")
        min_z_lift = float(forward_kinematics(q_cur_lift)[2, 3])
        up_path = build_vertical_path(
            q_cur_lift, q_above, joint_limits=self.ctrl.joint_limits, lock_pitch_to="start"
        )
        return self._run_path(
            up_path,
            mode=f"teach_{point.kind}_lift",
            speed_scale=max(0.60, 1.05 * speed_scale),
            cancel=cancel,
            min_z_m=min_z_lift,
            hold_s=0.04,
            reset_integral=True,
        )

    def execute_program(
        self,
        program: TeachProgram,
        *,
        cancel_event: threading.Event | None = None,
        on_step: StepCallback | None = None,
    ) -> ExecutionResult:
        """Execute all loops of a TeachProgram and optionally return to Base pose."""
        cancel = cancel_event or self.ctrl._active_cancel
        cancel.clear()
        log = on_step or (lambda _msg: None)
        if not program.points:
            return ExecutionResult(False, "teach_program", "Program has no recorded points.")
        self._apply_floor_only(program.floor_z_m)

        last_res: ExecutionResult | None = None
        for loop_idx in range(1, max(1, int(program.loops)) + 1):
            log(f"--- Loop {loop_idx}/{program.loops} ({program.name}) ---")
            for pt in program.points:
                if cancel.is_set():
                    return ExecutionResult(False, "teach_program", "Cancelled by user.", cancelled=True)
                last_res = self.execute_point(
                    pt, speed_scale=program.speed_scale, floor_z_m=program.floor_z_m,
                    cancel_event=cancel, on_step=log,
                )
                if not last_res.success:
                    return last_res

        if program.return_to_base:
            log("Returning to Base position via floor-safe path...")
            q_cur = self.ctrl.read_state().q_estimated
            q_base, relaxed = resolve_safe_joint_target(
                np.asarray(program.base_q_rad, dtype=float),
                self.ctrl.collision,
                self.ctrl.joint_limits,
            )
            if relaxed:
                log("Base pose was tucked inside collision margin; relaxed to nearest safe pose.")
            path = self.plan_floor_safe_transit(q_cur, q_base, cancel_event=cancel)
            last_res = self._run_path(path, mode="teach_return_base", speed_scale=program.speed_scale, cancel=cancel)
            if not last_res.success:
                return last_res

        log("Sequence completed.")
        return last_res or ExecutionResult(True, "teach_program", "Completed.")
