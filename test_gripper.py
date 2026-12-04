import rclpy
from robot_controller import RobotController


def main():
    rclpy.init()
    robot = RobotController()

    try:
        print("Gripper test ready.")
        print("Commands: open, close, quit")

        while True:
            command = input("Enter command: ").strip().lower()

            if command == "open":
                robot.set_gripper(close=False)
                print("Open command accepted")

            elif command == "close":
                robot.set_gripper(close=True)
                print("Close command accepted")

            elif command == "quit":
                break

            else:
                print("Unknown command")

    finally:
        robot.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

