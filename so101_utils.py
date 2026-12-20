from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode  # pyright: ignore[reportMissingImports]
from pathlib import Path
import draccus
import time

def load_calibration(hk_robot, calibration_dir=None):
    """
    Loads calibration data from <calibration_dir>/<hk_robot>.json.

    Args:
        hk_robot: Name of the robot, used to locate the calibration file
            at <calibration_dir>/{hk_robot}.json.
        calibration_dir: Directory containing the calibration JSON files.
            Defaults to the calibration_files directory next to this module.

    Returns:
        dict[str, MotorCalibration]: Mapping from motor name (e.g.
        "shoulder_pan") to its MotorCalibration.

    Raises:
        FileNotFoundError: If no calibration file exists for hk_robot.
    """
    if calibration_dir is None:
        calibration_dir = Path(__file__).resolve().parent / "calibration_files"
    fpath = Path(calibration_dir) / f'{hk_robot}.json'
    with open(fpath) as f, draccus.config_type("json"):
        calibration = draccus.load(dict[str, MotorCalibration], f)
        return calibration

def setup_motors(calibration, PORT_ID):
    """
    Initializes and configures the SO-101 arm's Feetech STS3215 motor bus.

    Args:
        calibration: dict[str, MotorCalibration] as returned by
            load_calibration(), applied to the bus so motor readings/
            commands are mapped through each joint's homing offset and
            limits.
        PORT_ID: Serial port identifier for the arm's USB adapter
            (e.g. "/dev/ttyACM0" or "COM3").

    Returns:
        FeetechMotorsBus: Connected and configured motor bus, ready for
        read/write calls. Torque is re-enabled on exiting the
        torque_disabled() context.
    """
    norm_mode_body = MotorNormMode.DEGREES    # LeRobot 0.7.1 supports DEGREES;
                                                # convert to/from radians in the caller.
    bus = FeetechMotorsBus(
                port=PORT_ID,
                motors={
                    "shoulder_pan": Motor(1, "sts3215", norm_mode_body),
                    "shoulder_lift": Motor(2, "sts3215", norm_mode_body),
                    "elbow_flex": Motor(3, "sts3215", norm_mode_body),
                    "wrist_flex": Motor(4, "sts3215", norm_mode_body),
                    "wrist_roll": Motor(5, "sts3215", norm_mode_body),
                    "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
                },
                calibration=calibration,
            )
    bus.connect(True)

    with bus.torque_disabled():
        bus.configure_motors()
        for motor in bus.motors:
            bus.write("Operating_Mode", motor, OperatingMode.POSITION.value)
            bus.write("P_Coefficient", motor, 32)   # Default 32
            bus.write("I_Coefficient", motor, 0)    # Default 0
            bus.write("D_Coefficient", motor, 32)   # Default 32
    return bus

def move(bus, desired_position, duration):
    """
    Trajectory generator for joint-space straight line path with linear time scaling.

    NOTE. Moving time not exactly duration seconds since this doesn't take in to account
        the time spent in computing the midpoints. This might have a significant effect on
        computationally heavier trajectory generators.

    Args:
        bus: Connected motor bus.
        desired_position: Goal joint configuration as a joint angle dictionary 
            (See SO-101 Robot Arm Setup Section 5.3).
        duration: Duration of the movement in seconds. Must be >= 0.

    Returns:
        None.
    """
    f_loop = 50     # Interpolation loop frequency in Hz.
                    # Use between 50-100, bus can't handle much higher

    if duration <= 0:
        bus.sync_write("Goal_Position", desired_position, normalize=True)
        return

    start_time = time.monotonic()
    starting_pose = bus.sync_read("Present_Position")

    while True:
        t = time.monotonic() - start_time
        if t > duration:
            break

        # Linear tine scaling, s ∈ [0,1], must make sure s doesn't exceed 1
        s = min(t / duration, 1)

        # Interpolation step
        position_dict = {}
        for joint in desired_position:
            p0 = starting_pose[joint]
            pf = desired_position[joint]
            position_dict[joint] = (1 - s) * p0 + s * pf

        # Send command
        bus.sync_write("Goal_Position", position_dict, normalize=True)

        time.sleep(1/f_loop)

    bus.sync_write("Goal_Position", desired_position, normalize=True)
    
def hold(duration):
    """
    Holds the arm in place for duration seconds.

    Args:
        duration: Time to hold in seconds. Must be >= 0.

    Returns:
        None.
    """
    start_time = time.monotonic()
    while True:
        t = time.monotonic() - start_time
        if t > duration:
            break
        time.sleep(0.02)  # 50 Hz loop
