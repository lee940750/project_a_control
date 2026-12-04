import rclpy
from robot_controller import RobotController


def main():
    rclpy.init()
    robot = RobotController()

    try:
        print("Waiting for robot feedback...")

        while rclpy.ok() and robot.current_pose is None:
            rclpy.spin_once(robot, timeout_sec=0.1)

        current = robot.current_pose.copy()

        print("Current TCP:", current)

        robot.move_to(
            position=current,
            motion_type="PTP_T",
            velocity=0.1,
            execute=False
        )

    finally:
        robot.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
