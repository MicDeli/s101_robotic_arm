# Technical Report (ROBO_TEAM): Kinematic Model, Inverse Kinematics and Cartesian Control of the LeRobot SO-101

**Team members:** Palaniappan Apurva, Adrah Michael, Karmacharya Harjit

## Abstract

This report summarizes the kinematic model, damped least-squares inverse kinematics, Cartesian trajectory generation, MuJoCo validation and physical demonstration of the LeRobot SO-101. The model is validated against MuJoCo and physical measurements, and the complete pipeline is demonstrated both in simulation and on the connected hardware.

## 1. Kinematic model

The SO-101 follower arm has five revolute joints that position and orient the tool, plus a gripper-jaw servo that does not move the tool frame. The base frame `{0}` has its origin at the centre of the base plate, with `x` forward, `y` left and `z` up. The tool frame `{e}` is the URDF `gripper_frame_link` at the tool point between the jaws. The zero configuration `q = 0` is the calibration pose: upper arm vertical, forearm horizontal forward, gripper forward.

| `i` | Joint (motor ID) | Axis `w_i` | Point `p_i` [m] | Limits [rad] | Limits [deg] |
|---|---|---|---|---|---|
| 1 | shoulder_pan (1) | `(0,0,-1)` | `(0.0388, 0, 0.0624)` | ±1.920 | ±110.0 |
| 2 | shoulder_lift (2) | `(0,1,0)` | `(0.0692, -0.0183, 0.1166)` | ±1.745 | ±100.0 |
| 3 | elbow_flex (3) | `(0,1,0)` | `(0.0972, -0.0183, 0.2292)` | ±1.690 | ±96.8 |
| 4 | wrist_flex (4) | `(0,1,0)` | `(0.2321, -0.0183, 0.2344)` | ±1.658 | ±95.0 |
| 5 | wrist_roll (5) | `(-1,0,0)` | `(0.2932, -0.0002, 0.2344)` | -2.744…2.841 | -157.2…162.8 |

*Table 1 – Joint axes and limits in the base frame at `q = 0` (from the official URDF).*

The shoulder-lift, elbow and wrist-flex axes are parallel and offset 18.3 mm to the `-y` side of the pan axis, so the out-of-plane geometry is retained explicitly.

### 1.1 Product-of-Exponentials formulation

Each joint `i` is represented by a screw axis `S_i = (w_i, v_i)` with `v_i = -w_i × p_i` in the base frame at `q = 0`. The home pose is

```latex
M = [ 0        0       1  0.39136
      sin α    cos α   0 -0.00001
     -cos α    sin α   0  0.22647
      0        0       0  1       ],   α = 0.0486795 rad = 2.79°
```

The angle `α` is the CAD wrist-roll mounting offset and is kept in the model. The tool pose for joint angles `q` is the product of five screw motions:

```latex
T_0e(q) = e^[S_1]q_1 e^[S_2]q_2 e^[S_3]q_3 e^[S_4]q_4 e^[S_5]q_5 M,
T_0e = [ R_e  p_e
         0    1   ].
```

For a revolute joint,

```latex
e^[S]θ = [ R  p
           0  1 ],
R = I + sin θ [w] + (1 - cos θ)[w]^2,
p = (I θ + (1 - cos θ)[w] + (θ - sin θ)[w]^2) v.
```

The implementation uses this closed Rodrigues form rather than a general matrix exponential. The parameters are generated from the official URDF by `derive_poe_from_urdf.py`; the planar special case (`q_1 = q_5 = 0`) agrees with the nested `y`-rotations to `1.7e-16 m` over 200 random configurations, and the worked example `q = (0.5, -0.4, 0.9, 0.3, -1.2)` rad gives `p_e = (0.2549, -0.1098, 0.0550) m`, matching MuJoCo to `4.5e-9 m`.

![SO-101 kinematic skeleton](report_latex/figures/so101_kinematic_diagram.png)

*Figure 1 – SO-101 kinematic skeleton at `q = 0` (a) and at a sample configuration (b, c). Frame axes: `x` red, `y` green, `z` blue.*

### 1.2 Implementation and validation

Forward kinematics and model constants live in `forward_kinematics.py` and `so101_model.py`. The 12 tests in `test_fk.py` pass, and `validate_fk_mujoco.py` compares the model with the official MuJoCo model over 1000 random configurations: maximum position error `1.5e-8 m`, mean `7.9e-9 m`, RMS `9.1e-9 m`; maximum orientation error `6.7e-8 rad`. Named configurations agree to `1.0e-8 m` and `4.2e-8 rad`. The MuJoCo `gripperframe` site differs from the URDF tool frame by a fixed -90° rotation about tool `y`, which the validation script compensates.

Because the MuJoCo model shares the CAD geometry, link dimensions were also measured on the physical arm: all differences are within 4.6 mm (the largest is the pan-to-lift forward dimension, where the 18.3 mm lateral offset explains the straight-line measurement difference). The model remains rigid-body only: servo compliance, backlash, gear play, calibration offsets and printed-part tolerances are not represented.

## 2. Jacobian and inverse kinematics

### 2.1 Jacobian and damped least-squares solver

The geometric (point) Jacobian maps joint rates to tool linear and angular velocity:

```latex
[ṗ_e; ω_e] = J(q) q̇,   J(q) ∈ R^(6×5),
J_i(q) = [ w_i(q) × (p_e(q) - p_i(q));  w_i(q) ].
```

Here `w_i(q)` and `p_i(q)` are the joint axis and a point on it after the preceding joints have moved; the implementation carries each axis through the same product of exponentials used for forward kinematics. The analytical Jacobian in `jacobian.py` agrees with central finite differences over 500 random configurations to a maximum absolute difference of `2.44e-10` (step `1e-6 rad`).

For a position target `p*` or pose target `T*`, the error vector is

```latex
e(q) = [ p* - p_e(q);  α Log(R* R_e(q)^T) ],   α = 0.2,
```

where the orientation block is used only for pose targets. The damped least-squares update is

```latex
Δq = J^T (J J^T + λ² I)^-1 e,   λ = 0.01,
```

followed by a step cap `||Δq|| ≤ 0.2 rad` and joint-limit clipping. Iteration stops at position error `≤ 1e-4 m` and (for poses) orientation error `≤ 1e-3 rad`, or after 200 iterations. Damping keeps the step bounded near singularities; the solver is implemented in `inverse_kinematics.py` and accepts either a `(3,)` position or a `(4,4)` homogeneous pose.

### 2.2 Validation and limitations

The 13 tests in `test_ik.py` pass. `validate_ik_mujoco.py` checks five reachable targets A–E defined in `ik_targets.py`: all converge in 2–4 iterations, with position errors `2.05e-6`–`9.98e-5 m` in position mode and `1.88e-5`–`6.18e-5 m` (orientation `3.66e-5`–`1.21e-4 rad`) in pose mode. The unreachable target `(0.5, 0, 0) m` correctly fails to converge after 200 iterations with a final error of `3.62e-2 m`. The smallest singular value of `J` is `0.029`–`0.081` at the reachable targets and `0.0013` at the unreachable target, so damping is essential. Because the arm has five joints, pose targets are solved only in the least-squares sense and may retain an orientation residual; the local solver can also converge to a different solution or stall near singularities. Validation against MuJoCo checks the implementation, not the physical arm, where calibration and compliance dominate.

## 3. Cartesian control and hardware demonstration

### 3.1 Single-target Cartesian command

`robot_control.py` implements `plan_cartesian_command()`, which accepts a base-frame position `(3,)` or pose `(4,4)`, solves IK from the current configuration, checks limits and returns a sampled joint command stream. A single-target move is a joint-space quintic blend

```latex
s(τ) = 10τ³ - 15τ⁴ + 6τ⁵,
q(t) = q_start + s(t/T) (q_goal - q_start),
```

so joint velocity and acceleration are zero at both ends; commands are sampled at 50 Hz. `evaluate_target()` checks the final pose with forward kinematics. The terminal prompt prints an approximate workspace box (about `x = -0.337…0.466`, `y = -0.428…0.426`, `z = -0.232…0.536 m`), then validates the target with IK and re-prompts if unreachable. For the example target `(0.33673, -0.06428, 0.23840) m`, the simulated command converges in 2 iterations with a `0.011 mm` IK residual and a `0.260 mm` final position error; `cartesian_target_demo.py` prints PASS. `cartesian_target.py` provides the same prompt and execution on hardware.

### 3.2 Figure-eight trajectory and simulation

`trajectory.py` generates a tilted figure-eight around the measured tool position with half-width 0.1 m, half-height 0.06 m and a 45° plane tilt. `mujoco_demo.py` uses 241 Cartesian waypoints, solves IK sequentially with the previous solution as the next initial guess, checks the maximum joint step and samples the joint path at 50 Hz. The planned path has 401 command samples over 8 s, maximum IK residual `0.020 mm` and largest joint step `2.992°`. Simulation gives RMS tracking error `0.308 mm`, peak error `0.499 mm` and settled endpoint error `0.263 mm` (Figure 2). The viewer is enabled with `--viewer`; the trajectory plot is saved as `figure_eight_tracking.png`.

![Figure-eight simulation](report_latex/figures/figure_eight_tracking.png)

*Figure 2 – Commanded and MuJoCo figure-eight path projected onto the tilted plane. RMS error 0.308 mm, peak 0.499 mm, settled endpoint 0.263 mm.*

### 3.3 Physical SO-101 run

`lerobot_demo.py` connects through `so101_utils.py` using the saved `hk_robot.json` calibration. The arm first moves to the home pose `q = 0` over 2 s with a 50 Hz linear joint interpolation, settles, reads the measured home pose, then plans the figure-eight from that pose and streams open-loop commands at 50 Hz while holding the gripper. Measured joint positions are logged at 10 Hz; the resulting CSV and tracking plot are saved as `figure_eight_tracking_hardware.csv` and `figure_eight_tracking_hardware.png`. On the connected COM3 run, 82 samples were logged. The measured path had RMS error `16.14 mm`, mean `15.55 mm`, median `15.23 mm`, 95th-percentile `24.76 mm` and peak `26.06 mm` at `t = 3.98 s`, with final endpoint error `14.85 mm` (Table 2). The mean signed offset was `(+1.08, +0.11, -14.50) mm`, so the measured path lies about 14.5 mm below the commanded path on average; the largest errors occur during the middle of the motion (RMS `17.22 mm` for 2–4 s and `17.61 mm` for 4–6 s, versus `14.33 mm` in the first 2 s). Figure 3 shows the offset and distortion relative to the commanded loop. This is consistent with calibration zero offsets, servo compliance, backlash and open-loop control at 10 Hz sampling; repeatability requires further runs.

![Hardware figure-eight](report_latex/figures/figure_eight_tracking_hardware.png)

*Figure 3 – Connected-arm figure-eight run on COM3: commanded and measured hardware paths projected onto the tilted plane. RMS error 16.14 mm, peak 26.06 mm at 3.98 s, final endpoint error 14.85 mm.*

| Quantity | Value |
|---|---|
| Logged samples | 82 at 10 Hz |
| Commanded duration | 8 s |
| RMS / mean / median error | 16.14 / 15.55 / 15.23 mm |
| 95th-percentile / peak error | 24.76 / 26.06 mm |
| Peak error time | `t = 3.98 s` |
| Final endpoint error | 14.85 mm |
| Mean signed offset `(x,y,z)` | `(+1.08, +0.11, -14.50) mm` |

*Table 2 – Measured hardware tracking statistics from the COM3 figure-eight run.*

`run_ik_targets.py` retains the named IK target sequence A–E on the physical arm with `--check`, `--home` and `--execute`. All hardware scripts require the arm to be supported during connection, ask for confirmation before motion and check joint/command limits.

### 3.4 Validation summary and limitations

The full test suite passes: 32 tests total (12 FK, 13 Jacobian/IK and 7 Cartesian controller tests). Simulation and dry-run checks pass, as does the connected hardware run summarized in Table 2. Main limitations are:

- The single-target trajectory is a joint-space quintic, not a Cartesian straight line; the tool path between endpoints is not guaranteed straight.
- Five joints cannot realize an arbitrary 6D pose; pose targets are solved in the least-squares sense and may retain orientation error.
- The terminal workspace box is an axis-aligned approximation; IK remains the authority on reachability.
- Hardware accuracy is limited by calibration offsets, servo compliance, backlash and open-loop control; the reported run is a single data point.
- Figure-eight dimensions, tilt and duration are fixed constants in the demo, and changing them requires editing the constants or CLI.

## References

1. K. M. Lynch and F. C. Park, *Modern Robotics: Mechanics, Planning, and Control*, Cambridge University Press, 2017, ch. 3–4.
2. TheRobotStudio, SO-ARM100 repository: `so101_new_calib.urdf`, `so101_new_calib.xml` and meshes. <https://github.com/TheRobotStudio/SO-ARM100>
3. E. Todorov, T. Erez and Y. Tassa, “MuJoCo: A physics engine for model-based control,” *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2012.
4. S. R. Buss, “Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least Squares methods,” University of California, San Diego, 2004.
