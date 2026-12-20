# LeRobot SO-101 – IK-based Cartesian Control

**Team members:**
  Palaniappan Apurva,
  Adrah Michael,
  Karmacharya Harjit,


Course project for *Introduction to Robotic Manipulation*: kinematic modelling, inverse kinematics and Cartesian control of a LeRobot SO-101 arm, validated in MuJoCo and demonstrated on hardware.

**Status:**  
Phase 1 (kinematic model + forward kinematics + validation) complete.  
Phase 2 (Manipulator Jacobian + DLS inverse kinematics + MuJoCo validation) complete.  
Phase 3 (trajectory, Cartesian control, hardware scripts) complete; simulation and offline hardware checks pass, real-arm run pending.

## Setup

```bash
# Python 3.12 (e.g. via Miniforge)
conda create -n lerobot_ik python=3.12 -y && conda activate lerobot_ik
pip install -r requirements.txt
```

The official SO-101 model (URDF, MuJoCo XML, meshes) is included in `models/so101/`
(source: TheRobotStudio/SO-ARM100, `Simulation/SO101`).

## Run

```bash
pytest tests                                   # unit tests (FK, Jacobian, IK, Cartesian controller)
python simulation/validate_fk_mujoco.py        # FK vs MuJoCo, writes results/
python simulation/validate_jacobian_fd.py      # Jacobian vs finite differences, writes results/
python simulation/validate_ik_mujoco.py        # DLS IK vs MuJoCo, writes results/
python tools/plot_kinematics.py                # kinematic diagram figure
python tools/plot_ik_cases.py                  # one diagram per IK validation case
python tools/visualize_ik.py                   # interactive MuJoCo IK viewer
python tools/visualize_ik.py --base-only       # hold the q = 0 base pose in MuJoCo
python simulation/mujoco_demo.py               # figure-eight trajectory, writes results/
python simulation/mujoco_demo.py --viewer      # figure-eight trajectory in MuJoCo viewer
python simulation/cartesian_target_demo.py      # prompt for x y z, plan and run in MuJoCo
python simulation/cartesian_target_demo.py --viewer # same, with the MuJoCo viewer
python tools/derive_poe_from_urdf.py           # re-derive PoE parameters from the URDF
```

Final demonstration (Phase 3): `simulation/mujoco_demo.py` (figure-eight, `--viewer` for interactive viewing), `simulation/cartesian_target_demo.py`, `hardware/lerobot_demo.py`, `hardware/cartesian_target.py`.

## Hardware

`hardware/lerobot_demo.py` previews, reads back, or runs the figure-eight
trajectory on the arm:

```bash
python hardware/lerobot_demo.py --dry-run                              # offline preview
python hardware/lerobot_demo.py --port COM3 --id hk_robot              # readback only
python hardware/lerobot_demo.py --port COM3 --id hk_robot --execute    # run the figure-eight
```

`--execute` asks for confirmation, first moves to the home pose (q = 0) over
`--home-duration` (2 s by default), then plans the figure-eight around the
measured home gripper position and streams the 50 Hz joint commands while
holding the gripper. Use `--duration` to change the figure-eight duration,
`--yes` to skip the prompt, and `--disable-torque-on-exit` to release the arm
afterwards.

### IK target sequence on hardware

`hardware/run_ik_targets.py` is the physical-arm counterpart of
`tools/visualize_ik.py`. It uses the course `so101_utils.py` motor bus and
loads the calibration from `calibration_files/<id>.json` (`hk_robot` by
default). It needs the `lerobot` package with serial support; it is not in
`requirements.txt`, which only covers the simulation.

```bash
pip install "lerobot[serial-motors]"
python hardware/run_ik_targets.py                                        # dry run
python hardware/run_ik_targets.py --check --port COM3                    # read only
python hardware/run_ik_targets.py --home --port COM3                     # move to base pose q=0
python hardware/run_ik_targets.py --port COM3 --execute                  # move the arm
```

`--id` selects `calibration_files/<id>.json`; pass `--calibration-dir` to use
another directory. `--check` prints the current joint angles and end-effector
position; `--home` slowly moves to the base pose q = 0 so you can confirm the
calibration zero before running targets. To compare,
`python tools/visualize_ik.py --base-only` shows the same base pose in MuJoCo
with the target markers. The script starts from the measured configuration,
moves with the `so101_utils.move` linear interpolation over `--duration`
(2 s per target by default), and skips the unreachable target unless
`--include-unreachable` is given. The arm holds torque on exit by default; add
`--disable-torque-on-exit` to release it.

### Cartesian target input

`src/robot_control.py` provides `plan_cartesian_command(target, start_q)`,
which accepts either a base-frame position `[x, y, z]` or a homogeneous pose
`T_desired` and returns a 50 Hz quintic joint trajectory. The terminal helper
`prompt_and_plan_cartesian_target(start_q)` prints the approximate Cartesian
workspace limits, validates the entered point, solves IK, and repeats the
prompt until a reachable target is provided.

Simulation:

```bash
python simulation/cartesian_target_demo.py
python simulation/cartesian_target_demo.py --viewer
```

It prompts for `x y z`, shows the approximate limits, plans the move, runs it
in MuJoCo, and reports the final position error and `PASS`/`FAIL`.

Hardware:

```bash
python hardware/cartesian_target.py --port COM3 --id hk_robot
```

This uses the measured joint pose as the start, prompts for `x y z`, streams
the planned trajectory to the arm while holding the gripper, reads the final
joint state back, and reports whether the target was reached. Use
`--reach-position-tol` to change the final tolerance (default 10 mm).

## Layout

| Path | Content |
|---|---|
| `src/so101_model.py` | PoE parameters: screw axes, home pose, joint limits |
| `src/forward_kinematics.py` | `forward_kinematics(q)`, `forward_kinematics_pose(q)`, `joint_frames(q)` |
| `src/jacobian.py` | `geometric_jacobian(q)` (6×5 point Jacobian `[p_dot; omega]`) |
| `src/inverse_kinematics.py` | `inverse_kinematics(target, q0, ...)` (DLS), `IKResult` |
| `src/ik_targets.py` | Shared IK validation targets A-E, unreachable target and tolerances |
| `simulation/validate_fk_mujoco.py` | FK validation against the MuJoCo model |
| `simulation/validate_jacobian_fd.py` | Analytic Jacobian versus central finite differences over random configurations |
| `simulation/validate_ik_mujoco.py` | IK validation against MuJoCo: named reachable targets (position and pose) and an unreachable target |
| `src/robot_control.py` | Cartesian waypoint/command planning, quintic sampling, target reach check, workspace bounds and terminal target prompt |
| `src/trajectory.py` | Quintic blend, figure-eight path and joint-path interpolation |
| `simulation/mujoco_demo.py` | Figure-eight trajectory in MuJoCo (merged demo; `--viewer` for interactive viewing) |
| `simulation/cartesian_target_demo.py` | Terminal `x y z` prompt, IK plan and MuJoCo execution |
| `tests/` | FK, Jacobian, IK and Cartesian controller unit tests (`test_fk.py`, `test_ik.py`, `test_robot_control.py`) |
| `tools/plot_kinematics.py` | Kinematic diagram (`so101_kinematic_diagram.png`) |
| `tools/plot_ik_cases.py` | One kinematic diagram per IK validation case (`ik_case_*.png`) |
| `tools/visualize_ik.py` | Interactive MuJoCo viewer for the IK targets |
| `tools/derive_poe_from_urdf.py` | Re-derive the PoE parameters from the URDF |
| `hardware/cartesian_target.py` | Accepts cartesian point inputs (x, y, z) and runs the trajectory from current point |
| `hardware/run_ik_targets.py` | Run the IK target sequence on the physical SO-101 via `so101_utils.py` |
| `hardware/lerobot_demo.py` | Preview, read back, or home then run the figure-eight trajectory on the physical SO-101 |
| `so101_utils.py` | Course motor-bus helper: load calibration, configure bus, move/hold |
| `so101_hardware_template.py` | Minimal physical-arm example (move to base pose and hold) |
| `calibration_files/` | Saved robot calibration (`hk_robot.json`) |
| `docs/Technical_report.md` | Frames, PoE, IK, Cartesian control, demos and hardware integration |
| `results/` | Figures and validation data |
| `models/so101/` | Official URDF, MuJoCo XML and meshes |

## Conventions

Metres and radians. Base frame {0}: x forward, y left, z up. End-effector frame = URDF `gripper_frame_link`. Joint order: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll. See `docs/Technical_report.md`.

IK accepts either a 3D position `(3,)` (orientation free) or a homogeneous pose `(4, 4)` (full 6D, solved in the least-squares sense since the arm has 5 DoF). The solver is damped least squares (`damping = 1e-2`, `orientation_weight = 0.2`) with joint-limit clamping and a `max_step` cap; convergence is checked against `position_tol = 1e-4` m and `orientation_tol = 1e-3` rad.
