# LeRobot SO-101 – Kinematic Modelling, IK and Cartesian Control

**Team members:** Palaniappan Apurva, Adrah Michael, Karmacharya Harjit

Course project for *Introduction to Robotic Manipulation*: kinematic modelling, inverse kinematics and Cartesian control of a LeRobot SO-101 arm, validated in MuJoCo and demonstrated on the physical robot.

## Project description

The project builds a complete kinematic and control pipeline for the five-joint SO-101 arm:

- Product-of-Exponentials forward kinematics and geometric Jacobian.
- Damped least-squares inverse kinematics for position and pose targets.
- Cartesian trajectory generation with a joint-space quintic blend.
- A figure-eight demonstration in MuJoCo and on the physical arm.
- A terminal Cartesian target demo for entering `x y z` coordinates.

**Status:** Phase 1 (kinematic model and validation), Phase 2 (Jacobian and IK) and Phase 3 (trajectory, Cartesian control and hardware demonstration) are complete. The figure-eight has been run on the connected arm; repeated hardware runs are still needed for repeatability analysis.

## Setup

The simulation requires Python 3.12 or newer. Run all commands from the repository root.

```bash
conda create -n lerobot_ik python=3.12 -y
conda activate lerobot_ik
pip install -r requirements.txt
```

The official SO-101 model (URDF, MuJoCo XML and meshes) is included in `models/so101/` (source: TheRobotStudio/SO-ARM100).

For the physical arm, install LeRobot with serial-motor support separately:

```bash
pip install "lerobot[serial-motors]"
```

The hardware scripts also require a connected arm and a calibration file such as `calibration_files/hk_robot.json`.

## Reproduce the validation results

```bash
pytest tests
python simulation/validate_fk_mujoco.py
python simulation/validate_jacobian_fd.py
python simulation/validate_ik_mujoco.py
```

Expected results:

- `pytest tests` reports **32 passed** (12 FK, 13 Jacobian/IK and 7 Cartesian-controller tests).
- FK agrees with MuJoCo to a maximum of `1.5e-8 m` and `6.7e-8 rad` over 1000 random configurations.
- The analytic Jacobian differs from central finite differences by at most `2.44e-10`.
- IK targets A–E converge in 2–4 iterations; the unreachable target U correctly fails after the iteration budget.

Validation data and figures are written under `results/data/` and `results/figures/`.

## Run the MuJoCo simulation

```bash
python simulation/mujoco_demo.py
python simulation/mujoco_demo.py --viewer
```

The default demo plans and runs the tilted figure-eight. It prints the IK residual, joint-limit margins, peak joint speeds and tracking errors, and writes:

- `results/figures/figure_eight_tracking.png`

`--viewer` opens the interactive MuJoCo viewer.

For a single Cartesian target entered in the terminal:

```bash
python simulation/cartesian_target_demo.py
python simulation/cartesian_target_demo.py --viewer
```

The demo prints the approximate workspace limits, prompts for `x y z`, solves IK, runs the quintic move and reports the final position error.

## Run the final demonstration

### Simulation

```bash
python simulation/mujoco_demo.py --viewer
python simulation/cartesian_target_demo.py --viewer
```

The figure-eight simulation result is approximately:

- 241 Cartesian waypoints and 401 commands over 8 s at 50 Hz.
- Maximum IK residual `0.020 mm`, largest joint step `2.992°`.
- RMS tracking error `0.308 mm`, peak error `0.499 mm`, settled endpoint error `0.263 mm`.

### Physical SO-101

Preview, read back, or execute the figure-eight:

```bash
python hardware/lerobot_demo.py --dry-run
python hardware/lerobot_demo.py --port COM3 --id hk_robot
python hardware/lerobot_demo.py --port COM3 --id hk_robot --execute
```

`--execute` first moves the arm to the home pose (`q = 0`) over `--home-duration` (2 s by default), then plans the figure-eight around the measured home pose and streams 50 Hz commands while holding the gripper. It asks for confirmation before moving; keep the workspace clear and the power switch within reach.

Each hardware run logs measured joint positions at 10 Hz and writes:

- `results/data/figure_eight_tracking_hardware.csv`
- `results/figures/figure_eight_tracking_hardware.png`

Use `--data-output` and `--plot-output` to change those paths. The connected COM3 run recorded RMS error `16.14 mm`, peak error `26.06 mm`, final endpoint error `14.85 mm`, and a mean vertical offset of about `14.5 mm` below the commanded path.

### Cartesian target on hardware

```bash
python hardware/cartesian_target.py --port COM3 --id hk_robot
```

This reads the current pose, prompts for `x y z`, plans the move, streams it at 50 Hz and reports whether the target was reached. Use `--reach-position-tol` to change the final tolerance (default 10 mm).

### Named IK targets on hardware

```bash
python hardware/run_ik_targets.py --check --port COM3
python hardware/run_ik_targets.py --home --port COM3
python hardware/run_ik_targets.py --port COM3 --execute
```

The script starts from the measured configuration, moves with `so101_utils.move()` and skips the unreachable target unless `--include-unreachable` is given.

## Main files

| Path | Description |
|---|---|
| `src/so101_model.py` | Joint names, limits, screw axes and home pose |
| `src/forward_kinematics.py` | Product-of-Exponentials forward kinematics |
| `src/jacobian.py` | Geometric point Jacobian |
| `src/inverse_kinematics.py` | Damped least-squares IK solver |
| `src/ik_targets.py` | Named IK validation targets A–E and unreachable target |
| `src/trajectory.py` | Quintic blend, figure-eight path and joint interpolation |
| `src/robot_control.py` | Cartesian command planning, target evaluation, workspace bounds and terminal prompt |
| `simulation/validate_fk_mujoco.py` | FK validation against MuJoCo |
| `simulation/validate_jacobian_fd.py` | Jacobian versus finite differences |
| `simulation/validate_ik_mujoco.py` | IK validation against MuJoCo |
| `simulation/mujoco_demo.py` | Figure-eight MuJoCo demo (`--viewer` for interactive viewing) |
| `simulation/cartesian_target_demo.py` | Terminal `x y z` target demo in MuJoCo |
| `hardware/lerobot_demo.py` | Home-then-figure-eight execution on the physical arm |
| `hardware/cartesian_target.py` | Terminal `x y z` target execution on the physical arm |
| `hardware/run_ik_targets.py` | Named IK target sequence on the physical arm |
| `so101_utils.py` | Calibration loading, motor-bus setup and move/hold helpers |
| `tests/` | Unit tests for FK, Jacobian, IK and Cartesian control |
| `tools/` | Kinematic plots, IK visualisation and PoE derivation |
| `docs/Technical_report.md` | Technical report source (Markdown) |
| `docs/technical_report.pdf` | Technical report (6-page PDF) |
| `docs/report_latex/report.tex` | LaTeX source for the technical report |
| `docs/report_latex/report.pdf` | Compiled technical report |
| `results/` | Generated validation data and figures |

## Conventions

- Units: metres and radians.
- Base frame `{0}`: `x` forward, `y` left, `z` up.
- End-effector frame: URDF `gripper_frame_link`.
- Joint order: `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`.
- IK accepts a 3D position `(3,)` (orientation free) or a homogeneous pose `(4, 4)` (solved in the least-squares sense because the arm has 5 DoF).
- The solver uses damped least squares (`damping = 1e-2`, `orientation_weight = 0.2`) with joint-limit clamping and a step cap. Convergence uses `position_tol = 1e-4 m` and `orientation_tol = 1e-3 rad`.
