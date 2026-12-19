"""Mode D interactive text-command parser and dispatcher for RobotController.

Direct XYZ coordinates (in mm) execute immediately without a separate ``POS``
confirmation, and motor torque remains enabled across consecutive commands.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .collision import BoxObstacle, SphereObstacle
from .config import PayloadConfig
from .so101_model import N_JOINTS

if TYPE_CHECKING:
    from .controller import ExecutionResult, RobotController

_HELP = (
    "Enter <x y z> in mm, J/RRT <5 deg>, JOG <dx dy dz mm>, HOME, SPEED, "
    "PAYLOAD, OBSTACLE, POS, STATUS, RECOVER, or EXIT."
)


def dispatch_interactive_command(ctrl: "RobotController", line: str) -> "ExecutionResult | None":
    """Parse and immediately execute one Mode D command (returns None on EXIT)."""
    from .controller import ExecutionResult

    raw = line.strip()
    if not raw:
        return ExecutionResult(True, "mode_d_interactive", "No input.")
    words = raw.replace(",", " ").split()
    cmd = words[0].upper()

    if cmd == "EXIT":
        return None
    if cmd == "POS":
        state = ctrl.read_state()
        return ExecutionResult(
            state.is_valid,
            "mode_d_interactive",
            f"EE XYZ [mm]: {np.round(state.ee_position_m * 1000, 2).tolist()} | "
            f"Joints [deg]: {np.round(np.rad2deg(state.q_estimated), 2).tolist()}",
            final_state=state,
        )
    if cmd == "STATUS":
        state = ctrl.read_state()
        return ExecutionResult(
            True,
            "mode_d_interactive",
            f"valid={state.is_valid}, faulted={ctrl.safety.is_faulted}, "
            f"torque_on={ctrl.backend.is_torque_enabled()}, payload={ctrl.dynamics.payload.mass_kg:.3f} kg, "
            f"obstacles={len(ctrl.collision.obstacles)}, speed_scale={ctrl._speed_scale:.2f}",
            final_state=state,
        )
    if cmd == "RECOVER":
        state = ctrl.read_state()
        ok, msg = ctrl.safety.recover(state)
        return ExecutionResult(ok, "mode_d_interactive", msg, final_state=state, faulted=ctrl.safety.is_faulted)
    if cmd == "SPEED":
        if len(words) != 2:
            return ExecutionResult(False, "mode_d_interactive", "Usage: SPEED <scale_0.1_to_1.5>")
        scale = float(words[1])
        if not 0.1 <= scale <= 1.5:
            return ExecutionResult(False, "mode_d_interactive", "Speed scale must be in [0.1, 1.5].")
        ctrl._speed_scale = scale
        return ExecutionResult(True, "mode_d_interactive", f"Speed scale set to {scale:.2f}.")
    if cmd == "PAYLOAD":
        if len(words) != 2:
            return ExecutionResult(False, "mode_d_interactive", "Usage: PAYLOAD <mass_kg>")
        mass = float(words[1])
        ctrl.dynamics.set_payload(PayloadConfig(mass_kg=mass))
        return ExecutionResult(True, "mode_d_interactive", f"Payload set to {mass:.3f} kg.")
    if cmd == "OBSTACLE":
        return _handle_obstacle(ctrl, words)
    if cmd == "HOME":
        return ctrl.move_joints_rrt(np.zeros(N_JOINTS))
    if cmd in ("J", "RRT"):
        if len(words) != N_JOINTS + 1:
            return ExecutionResult(False, "mode_d_interactive", f"Usage: {cmd} <j1 j2 j3 j4 j5 deg>")
        q_rad = np.deg2rad(np.array([float(w) for w in words[1:]], dtype=float))
        return ctrl.move_joints_direct(q_rad) if cmd == "J" else ctrl.move_joints_rrt(q_rad)
    if cmd == "JOG":
        if len(words) != 4:
            return ExecutionResult(False, "mode_d_interactive", "Usage: JOG <dx dy dz mm>")
        state = ctrl.read_state()
        delta_m = np.array([float(w) for w in words[1:]], dtype=float) / 1000.0
        return ctrl.move_cartesian(state.ee_position_m + delta_m)

    if len(words) != 3:
        return ExecutionResult(False, "mode_d_interactive", _HELP)
    return ctrl.move_cartesian(np.array([float(w) for w in words], dtype=float) / 1000.0)


def _handle_obstacle(ctrl: "RobotController", words: list[str]) -> "ExecutionResult":
    from .controller import ExecutionResult

    if len(words) >= 2 and words[1].upper() == "CLEAR":
        ctrl.collision.clear_obstacles()
        return ExecutionResult(True, "mode_d_interactive", "Cleared all obstacles.")
    if len(words) == 7 and words[1].upper() == "SPHERE":
        cx, cy, cz, r = (float(w) / 1000.0 for w in words[3:7])
        ctrl.collision.add_obstacle(SphereObstacle(words[2], (cx, cy, cz), r))
        return ExecutionResult(True, "mode_d_interactive", f"Added sphere obstacle '{words[2]}'.")
    if len(words) == 9 and words[1].upper() == "BOX":
        vals = [float(w) / 1000.0 for w in words[3:9]]
        ctrl.collision.add_obstacle(BoxObstacle(words[2], tuple(vals[:3]), tuple(vals[3:])))
        return ExecutionResult(True, "mode_d_interactive", f"Added box obstacle '{words[2]}'.")
    return ExecutionResult(
        False,
        "mode_d_interactive",
        "Usage: OBSTACLE CLEAR | SPHERE <name> <x y z r mm> | BOX <name> <x0 y0 z0 x1 y1 z1 mm>",
    )
