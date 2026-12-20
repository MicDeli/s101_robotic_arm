"""Shared IK validation targets and tolerances for the SO-101."""

import numpy as np

# Five reachable Cartesian targets, each defined by a joint configuration that
# reaches it (FK maps the configuration to the Cartesian target).
REACHABLE_GOALS = {
    "A": [0.2, -0.4, 0.6, -0.3, 0.5],
    "B": [-0.4, -0.5, 0.8, 0.2, -0.5],
    "C": [0.6, 0.2, -0.7, 0.4, 0.8],
    "D": [-0.7, 0.3, 0.5, -0.6, -0.8],
    "E": [0.1, -0.8, 1.0, 0.1, 0.3],
}
Q0_OFFSET = np.array([0.1, -0.2, 0.3, -0.1, 0.2])
POSITION_TOL = 1e-4
ORIENTATION_TOL = 1e-3

# The unreachable target is outside the robot's workspace
UNREACHABLE_TARGET = np.array([0.5, 0.0, 0.0])
