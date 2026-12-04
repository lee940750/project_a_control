import math
import time
import rclpy

from rclpy.node import Node

from tm_msgs.srv import SetPositions, SetIO
from tm_msgs.msg import FeedbackState


class RobotController(Node):

    def __init__(self, externally_spun=False, sfg=None):
        super().__init__("project_a_robot_controller")

        self.externally_spun = externally_spun
        self.sfg = sfg
        self.digital_inputs = {}

        # ==========================================
        # ROS 2 Service Clients
        # ==========================================

        self.pos_client = self.create_client(
            SetPositions,
            "/set_positions"
        )

        self.io_client = self.create_client(
            SetIO,
            "/set_io"
        )

        # ==========================================
        # Robot State
        # ==========================================

        self.current_pose = None
        self.current_joints = None

        self.tcp_speed = None
        self.joint_velocity = None

        self.robot_error = False
        self.e_stop = False
        self.safetyguard = False
        self.feedback_table_valid = False
        self.is_connected = False

        self.last_feedback_time = None

        # ==========================================
        # ROS 2 Subscriber
        # ==========================================

        self.feedback_sub = self.create_subscription(
            FeedbackState,
            "/feedback_states",
            self.feedback_callback,
            10
        )

        self.get_logger().info(
            "Project A Robot Controller initialized."
        )

    # ==============================================
    # Feedback Callback
    # ==============================================

    def feedback_callback(self, msg):

        # TCP Pose: m/rad -> mm/degree
        if len(msg.tool_pose) >= 6:
            self.current_pose = [
                msg.tool_pose[0] * 1000.0,
                msg.tool_pose[1] * 1000.0,
                msg.tool_pose[2] * 1000.0,
                math.degrees(msg.tool_pose[3]),
                math.degrees(msg.tool_pose[4]),
                math.degrees(msg.tool_pose[5])
            ]

        # Joint Angles: rad -> degree
        if len(msg.joint_pos) >= 6:
            self.current_joints = [
                math.degrees(q)
                for q in msg.joint_pos[:6]
            ]

        self.tcp_speed = list(msg.tcp_speed)
        self.joint_velocity = list(msg.joint_vel)

        self.robot_error = msg.robot_error
        self.e_stop = msg.e_stop
        self.safetyguard = msg.safetyguard_a
        self.feedback_table_valid = msg.is_data_table_correct

        self.is_connected = (
            msg.is_svr_connected
            and msg.is_sct_connected
        )

        self.digital_inputs = {
            "ee": tuple(msg.ee_digital_input),
            "cb": tuple(msg.cb_digital_input),
        }
        self.last_feedback_time = time.monotonic()

    # ==============================================
    # Get Robot State
    # ==============================================

    def get_robot_state(self):

        return {
            "tcp_pose": self.current_pose,
            "joint_angles": self.current_joints,
            "tcp_speed": self.tcp_speed,
            "robot_error": self.robot_error,
            "e_stop": self.e_stop,
            "safetyguard": self.safetyguard,
            "is_connected": self.is_connected
        }

    # ==============================================
    # Robot Status Check
    # ==============================================

    def check_robot_status(self):

        if self.last_feedback_time is None:
            raise RuntimeError(
                "No robot feedback received"
            )

        if time.monotonic() - self.last_feedback_time > 1.0:
            raise RuntimeError(
                "Robot feedback timeout"
            )

        if not self.is_connected:
            raise RuntimeError(
                "Robot communication disconnected"
            )

        if self.robot_error:
            raise RuntimeError(
                "Robot error detected"
            )

        if self.e_stop:
            raise RuntimeError(
                "Emergency stop activated"
            )

        if self.sfg is not None:
            if not self.feedback_table_valid:
                raise RuntimeError("TM feedback data table is invalid")
            if self.sfg.read_triggered():
                raise RuntimeError("TM SFG external safeguard activated")
        elif self.safetyguard:
            raise RuntimeError("Safety guard activated")

        return True

    # ==============================================
    # Check Target Reached
    # ==============================================

    def target_reached(self, target):

        if self.current_pose is None:
            return False

        if self.tcp_speed is None:
            return False

        if self.joint_velocity is None:
            return False

        if len(self.tcp_speed) < 3:
            return False

        if len(self.joint_velocity) < 6:
            return False

        # Position error (mm)
        position_error = math.dist(
            self.current_pose[:3],
            target[:3]
        )

        # Orientation error (degree)
        # This is a basic Euler-angle comparison.
        def angle_error(a, b):
            return abs((a - b + 180.0) % 360.0 - 180.0)

        orientation_error = max(
            angle_error(a, b)
            for a, b in zip(
                self.current_pose[3:],
                target[3:]
            )
        )

        # Linear TCP speed (m/s)
        linear_speed = math.sqrt(
            sum(v * v for v in self.tcp_speed[:3])
        )

        # Joint velocity (rad/s)
        max_joint_speed = max(
            abs(v) for v in self.joint_velocity[:6]
        )

        return (
            position_error < 3.0
            and orientation_error < 3.0
            and linear_speed < 0.005
            and max_joint_speed < 0.01
        )

    # ==============================================
    # Move Robot
    # ==============================================

    def move_to(
        self,
        position,
        motion_type="PTP_T",
        velocity=0.1,
        acc_time=None,
        timeout=30.0,
        execute=False
    ):

        # Validate input
        if motion_type not in ("PTP_T", "LINE_T"):
            raise ValueError(
                "Unsupported motion type"
            )

        if len(position) != 6:
            raise ValueError(
                "Position must contain 6 values"
            )

        target = [float(v) for v in position]

        if not all(math.isfinite(v) for v in target):
            raise ValueError(
                "Position contains invalid values"
            )

        # mm -> m, degree -> rad
        target_ros = [
            target[0] / 1000.0,
            target[1] / 1000.0,
            target[2] / 1000.0,
            math.radians(target[3]),
            math.radians(target[4]),
            math.radians(target[5])
        ]

        print("\n========== MOTION COMMAND ==========")
        print("Motion type:", motion_type)
        print("Target (mm, degree):", target)
        print("ROS target (m, rad):", target_ros)
        print("Velocity (m/s):", velocity)
        print("Acceleration time (ms):", acc_time)
        print("Execute:", execute)
        print("====================================\n")

        # Default: Dry Run
        if not execute:
            print("DRY RUN: no motion command sent")
            return False

        # Real movement is deliberately locked until
        # acceleration settings and physical safety
        # checks have been verified.
        if acc_time is None:
            raise ValueError(
                "acc_time must be verified and specified "
                "in milliseconds before real movement"
            )

        if not math.isfinite(velocity) or velocity <= 0:
            raise ValueError("Invalid velocity")

        if not math.isfinite(acc_time) or acc_time <= 0:
            raise ValueError("Invalid acceleration time")

        # Check robot status
        self.check_robot_status()

        if self.current_pose is None:
            raise RuntimeError(
                "No robot TCP pose received"
            )

        if not self.pos_client.wait_for_service(
            timeout_sec=min(2.0, timeout)
        ):
            raise RuntimeError(
                "SetPositions service unavailable"
            )

        # Build request
        request = SetPositions.Request()

        request.motion_type = (
            2 if motion_type == "PTP_T" else 4
        )

        request.positions = target_ros
        request.velocity = float(velocity)
        # The bundled driver multiplies this service field by 1000 for TMscript.
        request.acc_time = float(acc_time) / 1000.0

        request.blend_percentage = 0
        request.fine_goal = True

        # Send request
        self.check_robot_status()
        start = time.monotonic()

        future = self.pos_client.call_async(request)

        # Wait for service response
        while rclpy.ok() and not future.done():

            self.wait_for_callbacks()

            self.check_robot_status()

            if time.monotonic() - start > timeout:
                raise TimeoutError(
                    "SetPositions response timeout. "
                    "Robot motion status is unknown."
                )

        if not future.done():
            raise RuntimeError(
                "ROS shutdown before service response"
            )

        if future.exception() is not None:
            raise RuntimeError(
                str(future.exception())
            )

        response = future.result()

        if response is None or not response.ok:
            raise RuntimeError(
                "SetPositions rejected the command"
            )

        # ==========================================
        # Wait for Robot to Reach Target
        # ==========================================

        stable_start = None

        while rclpy.ok():

            self.wait_for_callbacks()

            self.check_robot_status()

            if self.target_reached(target):

                if stable_start is None:
                    stable_start = time.monotonic()

                # Stable for at least 0.5 seconds
                if time.monotonic() - stable_start >= 0.5:

                    print(
                        "Robot reached target and stabilized."
                    )

                    return True

            else:
                stable_start = None

            if time.monotonic() - start > timeout:
                raise TimeoutError(
                    "Robot motion timeout. "
                    "Motion has NOT been cancelled."
                )

        raise RuntimeError(
            "ROS shutdown while waiting for motion"
        )

    # ==============================================
    # Gripper Control
    # ==============================================

    def wait_for_callbacks(self):
        if self.externally_spun:
            time.sleep(0.05)
        else:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_for_input(self, module, pin, expected, timeout):
        deadline = time.monotonic() + timeout
        first_feedback = self.last_feedback_time
        while rclpy.ok() and time.monotonic() < deadline:
            self.check_robot_status()
            values = self.digital_inputs.get(module, ())
            if (self.last_feedback_time != first_feedback
                    and pin < len(values) and values[pin] == expected):
                return
            self.wait_for_callbacks()
        raise TimeoutError(f"Input {module}[{pin}] did not confirm state {expected}")

    def set_gripper(self, close, *, module=1, pin=0, closed_state=1, timeout=5.0):

        if not isinstance(close, bool):
            raise ValueError(
                "close must be True or False"
            )

        self.check_robot_status()

        if not self.io_client.wait_for_service(
            timeout_sec=min(2.0, timeout)
        ):
            raise RuntimeError(
                "SetIO service unavailable"
            )

        request = SetIO.Request()

        request.module = module
        request.type = 1
        request.pin = pin

        # True = Close, False = Open
        request.state = float(closed_state if close else 1 - closed_state)

        self.check_robot_status()
        future = self.io_client.call_async(request)

        start = time.monotonic()

        while rclpy.ok() and not future.done():

            self.wait_for_callbacks()

            self.check_robot_status()

            if time.monotonic() - start > timeout:
                raise TimeoutError(
                    "Gripper IO response timeout"
                )

        if not future.done():
            raise RuntimeError(
                "ROS shutdown before gripper response"
            )

        if future.exception() is not None:
            raise RuntimeError(
                str(future.exception())
            )

        result = future.result()

        if result is None or not result.ok:
            raise RuntimeError(
                "Gripper IO command failed"
            )

        print(
            "Gripper command accepted:",
            "CLOSE" if close else "OPEN"
        )

        return True


# ==============================================
# Main
# ==============================================

def main(args=None):

    rclpy.init(args=args)

    robot = RobotController()

    try:

        robot.get_logger().info(
            "Waiting for robot feedback..."
        )

        start = time.monotonic()

        # Wait for feedback
        while rclpy.ok() and robot.current_pose is None:

            rclpy.spin_once(
                robot,
                timeout_sec=0.05
            )

            if time.monotonic() - start > 10.0:
                raise TimeoutError(
                    "Robot feedback timeout"
                )

        # Check robot status
        #robot.check_robot_status()

        # Display robot state
        state = robot.get_robot_state()

        print("\n========== ROBOT STATE ==========")

        print("\nTCP Pose (mm, degree):")
        print(state["tcp_pose"])

        print("\nJoint Angles (degree):")
        print(state["joint_angles"])

        print("\nTCP Speed:")
        print(state["tcp_speed"])

        print("\nRobot Connected:")
        print(state["is_connected"])

        print("\nRobot Error:")
        print(state["robot_error"])

        print("\nEmergency Stop:")
        print(state["e_stop"])

        print("\nSafety Guard:")
        print(state["safetyguard"])

        print("\n=================================\n")

    except Exception as e:

        robot.get_logger().error(
            f"Error: {e}"
        )

    finally:

        robot.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
