"""Joint-space RRT* global motion planner for the 5-DoF SO-101 manipulator."""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from .collision import CollisionChecker
from .config import RRTStarConfig
from .dynamics import SO101Dynamics
from .jacobian import min_singular_value
from .so101_model import JOINT_LIMITS, N_JOINTS


@dataclass(frozen=True)
class PlanResult:
    """Outcome of a 5D joint-space RRT* planning query."""

    success: bool
    path: np.ndarray
    raw_path: np.ndarray
    cost: float
    raw_cost: float
    iterations: int
    planning_time_s: float
    min_clearance_m: float
    cancelled: bool
    reason: str


class RRTStarPlanner:
    """Asymptotically optimal RRT* planner in SO-101 joint space."""

    def __init__(
        self,
        collision_checker: CollisionChecker,
        config: RRTStarConfig | None = None,
        *,
        dynamics: SO101Dynamics | None = None,
        joint_limits: np.ndarray | None = None,
    ) -> None:
        self.collision = collision_checker
        self.config = config or RRTStarConfig()
        self.dynamics = dynamics
        limits = JOINT_LIMITS if joint_limits is None else np.asarray(joint_limits, dtype=float)
        if limits.shape != (N_JOINTS, 2) or np.any(limits[:, 0] >= limits[:, 1]):
            raise ValueError(f"Expected valid joint limits of shape ({N_JOINTS}, 2).")
        self.joint_limits = limits.copy()

    def _within_limits(self, q: np.ndarray) -> bool:
        return bool(np.all(q >= self.joint_limits[:, 0] - 1e-9) and np.all(q <= self.joint_limits[:, 1] + 1e-9))

    @staticmethod
    def _steer(q_from: np.ndarray, q_to: np.ndarray, max_step: float) -> np.ndarray:
        diff = q_to - q_from
        dist = float(np.linalg.norm(diff))
        return q_to.copy() if (dist <= max_step or dist <= 1e-12) else q_from + (max_step / dist) * diff

    @staticmethod
    def _fail(t0: float, reason: str, *, iters: int = 0, clearance: float = 0.0, cancelled: bool = False) -> PlanResult:
        empty = np.empty((0, N_JOINTS))
        return PlanResult(False, empty, empty, float("inf"), float("inf"), iters, time.perf_counter() - t0, clearance, cancelled, reason)

    def edge_cost(self, q_a: np.ndarray, q_b: np.ndarray, *, mid_clearance_m: float | None = None) -> float:
        """Multi-term edge cost combining distance, clearance, limits, torque, and singularity."""
        w = self.config.weights
        dist = float(np.linalg.norm(q_b - q_a))
        if dist <= 1e-12:
            return 0.0

        cost = w.distance * dist
        q_mid = 0.5 * (q_a + q_b)

        if w.clearance > 0.0:
            clr = mid_clearance_m if mid_clearance_m is not None else self.collision.check_configuration(q_mid).min_clearance_m
            if clr < w.soft_clearance_m:
                cost += w.clearance * dist * (w.soft_clearance_m / max(clr, 1e-4) - 1.0)

        if w.joint_limits > 0.0:
            half_span = 0.5 * (self.joint_limits[:, 1] - self.joint_limits[:, 0])
            center = 0.5 * (self.joint_limits[:, 0] + self.joint_limits[:, 1])
            proximity = float(np.max(np.abs(q_mid - center) / np.maximum(half_span, 1e-6)))
            if proximity > 0.75:
                cost += w.joint_limits * dist * ((proximity - 0.75) / 0.25) ** 2

        if w.torque > 0.0 and self.dynamics is not None:
            g_tau = self.dynamics.gravity_torque(q_mid)
            safe_lim = self.dynamics.config.torque_safety_factor * self.dynamics.motor.stall_torque_nm
            peak_util = float(np.max(np.abs(g_tau)) / max(safe_lim, 1e-6))
            cost += w.torque * dist * peak_util * (51.0 if peak_util > 1.0 else 1.0)

        if w.singularity > 0.0:
            s_min = min_singular_value(q_mid, position_only=True)
            if s_min < 0.04:
                cost += w.singularity * dist * (0.04 / max(s_min, 1e-4) - 1.0)
        return float(cost)

    def path_cost(self, path: np.ndarray) -> float:
        """Sum of multi-term edge costs along a polyline in joint space."""
        return float(sum(self.edge_cost(a, b) for a, b in zip(path[:-1], path[1:]))) if len(path) >= 2 else 0.0

    def smooth_path(self, path: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Shortcut-smooth a collision-free joint path while monotonically reducing cost."""
        if len(path) <= 2 or self.config.smooth_iterations <= 0:
            return path.copy()
        pts = [p.copy() for p in path]
        for _ in range(self.config.smooth_iterations):
            if len(pts) <= 2:
                break
            i = int(rng.integers(0, len(pts) - 2))
            j = int(rng.integers(i + 2, len(pts)))
            if np.linalg.norm(pts[i] - pts[j]) < 1e-9 or not self.collision.is_edge_valid(pts[i], pts[j]):
                continue
            old_cost = sum(self.edge_cost(pts[k], pts[k + 1]) for k in range(i, j))
            if self.edge_cost(pts[i], pts[j]) <= old_cost:
                pts = pts[: i + 1] + pts[j:]
        return np.asarray(pts, dtype=float)

    def _sample_config(
        self, rng: np.random.Generator, start: np.ndarray, goal: np.ndarray, lo: np.ndarray, hi: np.ndarray
    ) -> np.ndarray:
        if rng.random() < self.config.goal_bias:
            return goal.copy()
        if rng.random() < 0.35:
            span = np.maximum(np.abs(goal - start), 0.6)
            mid = 0.5 * (start + goal)
            return np.clip(rng.uniform(mid - span, mid + span), lo, hi)
        return rng.uniform(lo, hi)

    def _choose_parent(
        self,
        nodes: list[np.ndarray],
        costs: list[float],
        near_list: list[int],
        near_dists: np.ndarray,
        nearest_idx: int,
        q_new: np.ndarray,
    ) -> tuple[int, float]:
        best_parent = nearest_idx
        best_cost = costs[nearest_idx] + self.edge_cost(nodes[nearest_idx], q_new)
        w_dist = self.config.weights.distance
        for idx in near_list:
            if idx == nearest_idx or costs[idx] + w_dist * float(near_dists[idx]) >= best_cost:
                continue
            if not self.collision.is_edge_valid(nodes[idx], q_new):
                continue
            cand_cost = costs[idx] + self.edge_cost(nodes[idx], q_new)
            if cand_cost < best_cost:
                best_cost, best_parent = cand_cost, idx
        return best_parent, best_cost

    def _rewire(
        self,
        nodes: list[np.ndarray],
        parents: list[int],
        children: list[list[int]],
        costs: list[float],
        near_list: list[int],
        new_idx: int,
        best_parent: int,
        best_cost: float,
    ) -> None:
        q_new = nodes[new_idx]
        for idx in near_list:
            if idx == best_parent or idx == 0:
                continue
            new_idx_cost = best_cost + self.edge_cost(q_new, nodes[idx])
            if new_idx_cost + 1e-9 >= costs[idx] or not self.collision.is_edge_valid(q_new, nodes[idx]):
                continue
            if idx in children[parents[idx]]:
                children[parents[idx]].remove(idx)
            parents[idx] = new_idx
            children[new_idx].append(idx)
            delta = new_idx_cost - costs[idx]
            queue = deque([idx])
            while queue:
                cur = queue.popleft()
                costs[cur] += delta
                queue.extend(children[cur])

    def plan(
        self,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        *,
        cancel_event: threading.Event | None = None,
        seed: int | None = None,
        early_stop_after_goal_iters: int | None = None,
    ) -> PlanResult:
        """Plan a collision-free, cost-optimized joint path from ``q_start`` to ``q_goal``."""
        t0 = time.perf_counter()
        if early_stop_after_goal_iters is None:
            early_stop_after_goal_iters = self.config.early_stop_after_goal_iters
        start = np.asarray(q_start, dtype=float).reshape(-1)
        goal = np.asarray(q_goal, dtype=float).reshape(-1)
        if start.shape != (N_JOINTS,) or goal.shape != (N_JOINTS,):
            raise ValueError(f"Expected {N_JOINTS}-element start and goal joint configurations.")
        if not (self._within_limits(start) and self._within_limits(goal)):
            return self._fail(t0, "Start or goal violates joint limits.")

        start_rep = self.collision.check_configuration(start)
        if start_rep.violates_margin:
            return self._fail(t0, f"Start configuration violates collision safety margin ({start_rep.closest_pair}).", clearance=start_rep.min_clearance_m)
        goal_rep = self.collision.check_configuration(goal)
        if goal_rep.violates_margin:
            return self._fail(t0, f"Goal configuration violates collision safety margin ({goal_rep.closest_pair}).", clearance=goal_rep.min_clearance_m)

        if np.linalg.norm(goal - start) <= 1e-6:
            path = np.vstack([start, goal])
            return PlanResult(True, path, path.copy(), 0.0, 0.0, 0, time.perf_counter() - t0, min(start_rep.min_clearance_m, goal_rep.min_clearance_m), False, "Start and goal coincide.")
        if cancel_event is not None and cancel_event.is_set():
            return self._fail(t0, "Cancelled by caller.", cancelled=True)

        rng = np.random.default_rng(self.config.seed if seed is None else seed)
        nodes, parents, children, costs = [start.copy()], [-1], [[]], [0.0]
        best_goal_parent: int | None = None
        best_goal_cost, first_goal_iter = float("inf"), None
        if self.collision.is_edge_valid(start, goal):
            best_goal_parent, best_goal_cost, first_goal_iter = 0, self.edge_cost(start, goal), 0

        lo, hi = self.joint_limits[:, 0], self.joint_limits[:, 1]
        goal_reach = max(self.config.goal_tolerance_rad, self.config.search_radius_rad)
        cancelled, iters_done = False, 0

        for it in range(1, self.config.max_iterations + 1):
            iters_done = it
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            if time.perf_counter() - t0 >= self.config.timeout_s:
                break
            if early_stop_after_goal_iters is not None and first_goal_iter is not None and (it - first_goal_iter) >= early_stop_after_goal_iters:
                break

            q_rand = self._sample_config(rng, start, goal, lo, hi)
            node_mat = np.asarray(nodes)
            nearest_idx = int(np.argmin(np.linalg.norm(node_mat - q_rand, axis=1)))
            q_new = np.clip(self._steer(nodes[nearest_idx], q_rand, self.config.max_step_rad), lo, hi)
            if np.linalg.norm(q_new - nodes[nearest_idx]) < 1e-6 or not self.collision.is_edge_valid(nodes[nearest_idx], q_new):
                continue

            n_nodes = len(nodes)
            radius = min(
                self.config.search_radius_rad,
                max(self.config.max_step_rad, 1.5 * self.config.search_radius_rad * (np.log(n_nodes + 1) / (n_nodes + 1)) ** 0.2),
            )
            near_dists = np.linalg.norm(node_mat - q_new, axis=1)
            near_indices = np.flatnonzero(near_dists <= radius)
            if len(near_indices) > 10:
                near_indices = near_indices[np.argsort(near_dists[near_indices])[:10]]
            near_list = near_indices.tolist()
            if nearest_idx not in near_list:
                near_list.append(nearest_idx)

            best_parent, best_cost = self._choose_parent(nodes, costs, near_list, near_dists, nearest_idx, q_new)
            new_idx = len(nodes)
            nodes.append(q_new)
            parents.append(best_parent)
            children.append([])
            children[best_parent].append(new_idx)
            costs.append(best_cost)
            self._rewire(nodes, parents, children, costs, near_list, new_idx, best_parent, best_cost)

            if float(np.linalg.norm(goal - q_new)) <= goal_reach and self.collision.is_edge_valid(q_new, goal):
                g_cost = costs[new_idx] + self.edge_cost(q_new, goal)
                if g_cost < best_goal_cost:
                    best_goal_cost, best_goal_parent = g_cost, new_idx
                    if first_goal_iter is None:
                        first_goal_iter = it

        if not cancelled:
            for idx in np.flatnonzero(np.linalg.norm(np.asarray(nodes) - goal, axis=1) <= goal_reach):
                i = int(idx)
                if self.collision.is_edge_valid(nodes[i], goal):
                    g_cost = costs[i] + self.edge_cost(nodes[i], goal)
                    if g_cost < best_goal_cost:
                        best_goal_cost, best_goal_parent = g_cost, i

        if best_goal_parent is None:
            reason = "Cancelled by caller." if cancelled else "No collision-free path found before iteration/time budget."
            return self._fail(t0, reason, iters=iters_done, cancelled=cancelled)

        raw_list = [goal.copy()] if np.linalg.norm(goal - nodes[best_goal_parent]) > 1e-8 else []
        cur = best_goal_parent
        while cur >= 0:
            raw_list.append(nodes[cur].copy())
            cur = parents[cur]
        raw_path = np.asarray(raw_list[::-1], dtype=float)
        if len(raw_path) == 1:
            raw_path = np.vstack([raw_path[0], raw_path[0]])

        raw_cost = self.path_cost(raw_path)
        smoothed = self.smooth_path(raw_path, rng)
        traj_rep = self.collision.check_trajectory(smoothed)
        return PlanResult(
            success=not traj_rep.violates_margin,
            path=smoothed,
            raw_path=raw_path,
            cost=self.path_cost(smoothed),
            raw_cost=raw_cost,
            iterations=iters_done,
            planning_time_s=time.perf_counter() - t0,
            min_clearance_m=traj_rep.min_clearance_m,
            cancelled=cancelled,
            reason="OK" if not traj_rep.violates_margin else "Smoothed path violated clearance.",
        )
