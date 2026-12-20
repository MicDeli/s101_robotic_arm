"""Open-loop Goal_Position transfers used to approach/leave a working pose on hardware."""
from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from src.motion_profiles import quintic_blend
from src.so101_model import JOINT_NAMES


def transfer_degrees(
    backend,
    start_deg: np.ndarray,
    goal_deg: np.ndarray,
    label: str,
    *,
    speed_deg_s: float,
    control_hz: float,
    min_time_s: float,
    settle_s: float,
    num_retry: int = 1,
    cancel_event: threading.Event | None = None,
    on_tick: Callable[[int], None] | None = None,
) -> None:
    """Stream a quintic joint-space move in calibrated LeRobot degrees, clamped to servo limits."""
    delta = goal_deg - start_deg
    move_time = max(min_time_s, 1.875 * float(np.max(np.abs(delta))) / speed_deg_s)
    print(f"{label}: {move_time:.1f} s quintic joint transfer ({control_hz:g} Hz)")
    steps = int(np.ceil(move_time * control_hz))
    period = 1.0 / control_hz
    lim_deg = backend.calibrated_limits_deg()
    t0 = time.perf_counter()
    for k in range(1, steps + 1):
        if cancel_event is not None and cancel_event.is_set():
            return
        s = float(quintic_blend(min(1.0, k / steps)))
        cmd_deg = np.clip(start_deg + s * delta, lim_deg[:, 0], lim_deg[:, 1])
        backend.bus.sync_write(
            "Goal_Position", {n: float(v) for n, v in zip(JOINT_NAMES, cmd_deg)}, num_retry=num_retry
        )
        if on_tick is not None:
            on_tick(k)
        sleep = (t0 + k * period) - time.perf_counter()
        if sleep > 0.0:
            time.sleep(sleep)
    if cancel_event is None or not cancel_event.is_set():
        time.sleep(settle_s)
