import math

from tm_msgs.srv import SetPositions, SetIO
from tm_msgs.msg import FeedbackState
import rclpy
from rclpy.node import Node

__all__ = ['TMRobot']


def position_request(motion_type, position, velocity, acceleration_seconds, *,
                     blend_percentage=0, fine_goal=True):
    """Convert classroom mm/deg poses to the driver service units."""
    request = SetPositions.Request()
    if motion_type == "PTP_J":
        request.motion_type = SetPositions.Request.PTP_J
        request.positions = [math.radians(value) for value in position]
    elif motion_type in ("PTP_T", "LINE_T"):
        request.motion_type = getattr(SetPositions.Request, motion_type)
        request.positions = [value / 1000 for value in position[:3]] + [
            math.radians(value) for value in position[3:]
        ]
    else:
        raise ValueError(f"Unsupported TM motion type: {motion_type}")
    request.velocity = float(velocity)
    request.acc_time = float(acceleration_seconds)
    request.blend_percentage = blend_percentage
    request.fine_goal = fine_goal
    return request


def io_request(module, signal_type, pin, state):
    request = SetIO.Request()
    request.module = module
    request.type = signal_type
    request.pin = pin
    request.state = float(state)
    return request


class TMRobot(Node):

    position_xyz=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    position_Joint=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    ee_state=[0,0,0,0]
    robot_motion=False
    
    def __init__(self):
        super().__init__('TM_Robot')

        self.pos = self.create_client(SetPositions, "set_positions")
        self.io = self.create_client(SetIO, "set_io")
        for client in (self.pos, self.io):
            if not client.wait_for_service(timeout_sec=3.0):
                service = client.srv_name
                self.destroy_node()
                raise RuntimeError(
                    f"TM driver service {service} unavailable. "
                    "Check ROS_DOMAIN_ID and ROS_LOCALHOST_ONLY in both terminals."
                )

        self.subscription=self.create_subscription(FeedbackState,'feedback_states',self.TMstate_callback,10)
        self.subscription


    def Set_position(self, m_type, position, velocity=0.5, acc_time=0.2):
        request = position_request(
            m_type, position, velocity, acc_time, blend_percentage=10, fine_goal=False
        )
        self.future = self.pos.call_async(request)
        rclpy.spin_until_future_complete(self, self.future)
        return self.future.result()

    def Set_io(self, m_module, m_type, pin, m_state):
        request = io_request(
            getattr(SetIO.Request, m_module), getattr(SetIO.Request, m_type),
            pin, getattr(SetIO.Request, m_state),
        )
        self.future = self.io.call_async(request)
        rclpy.spin_until_future_complete(self, self.future)
        return self.future.result()
    

    
    def TMstate_callback(self, msg):
        self.ee_state[0] = msg.ee_digital_input[0]
        self.ee_state[1] = msg.ee_digital_input[1]
        self.ee_state[2] = msg.ee_digital_input[2]
        self.ee_state[3] = msg.ee_digital_input[3]

        self.position_xyz[0] = msg.tool_pose[0]*1000.0
        self.position_xyz[1] = msg.tool_pose[1]*1000.0
        self.position_xyz[2] = msg.tool_pose[2]*1000.0
        self.position_xyz[3] = msg.tool_pose[3]/3.14159*180.0
        self.position_xyz[4] = msg.tool_pose[4]/3.14159*180.0
        self.position_xyz[5] = msg.tool_pose[5]/3.14159*180.0

        self.position_Joint[0] = msg.joint_pos[0]/3.14159*180.0
        self.position_Joint[1] = msg.joint_pos[1]/3.14159*180.0
        self.position_Joint[2] = msg.joint_pos[2]/3.14159*180.0
        self.position_Joint[3] = msg.joint_pos[3]/3.14159*180.0
        self.position_Joint[4] = msg.joint_pos[4]/3.14159*180.0
        self.position_Joint[5] = msg.joint_pos[5]/3.14159*180.0



        # motor_speed_joint=msg.joint_vel[0]+msg.joint_vel[1]+msg.joint_vel[2]+msg.joint_vel[3]+msg.joint_vel[4]+msg.joint_vel[5]
        motor_speed_xyz=abs(msg.tcp_speed[0])+abs(msg.tcp_speed[1])+abs(msg.tcp_speed[2])+abs(msg.tcp_speed[3])+abs(msg.tcp_speed[4])+abs(msg.tcp_speed[5])
        
        
        if ((motor_speed_xyz)>0.000000000001):
            self.robot_motion=True
        else:
            self.robot_motion=False
