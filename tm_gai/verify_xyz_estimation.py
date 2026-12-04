import cv2
import numpy as np
import rclpy
import time
from tm_gai.ROS_TMMaster import TMRobot  # TM Robot Python SDK
from tm_msgs.msg import *
from tm_msgs.srv import *
from tm_gai.camera import Camera


# define working space world Z
# MANUALLY EDIT
Z_WORKING_SPACE = 190.5

# define the offset world Z
# MANUALLY EDIT
Z_OFFSET = 0

# define initial world point
# MANUALLY EDIT
WORLD_POINT_INIT = [350, -350, 285, 180, 0, 90]

# define the end world point
WORLD_POINT_END = [350, -350, 285, 180, 0, 90]

# define the finish of world point
WORLD_POINT_FIN = [350, -135, 285, 180, 0, 90]

# define global touching image point
PX, PY = 0, 0

# define camera id
CAMERA_ID = 0

# define the global video frame
frame = None

# define the 'clicked' flag
clicked = False

# define the calibration info path
PATH_CALIB_INFO = './gai_parameter/calibration_info'

def control_TM_arm(tm_robot, world_point_init: list, world_point_inter: list, world_point_end: list, world_point_fin: list):
    """
    Control the TM Arm

    :param tm_robot: the TM robot object.
    :param world_point_init: the initial world point.
    :param world_point_inter: the intermediate world point.
    :param world_point_end: the end world point.
    """

    # move to initial position
    # tm_robot.move(world_point_init, move_type='PTP_T', speed=2.5, blend_mode=False)
    tm_robot.Set_position("PTP_T",world_point_init.copy())
    time.sleep(5)

    # make the endeffector grasp the tcp
    # tm_robot.set_IO('endeffector', 0, 'HIGH')350
    # tm_robot.Set_io("MODULE_ENDEFFECTOR", "TYPE_DIGITAL_OUT", 0, "STATE_ON")
    # time.sleep(5) 

    # move to the intermediate position
    # tm_robot.move(world_point_inter, move_type='PTP_T', speed=2.5, blend_mode=False)
    tm_robot.Set_position("PTP_T",world_point_inter.copy())
    time.sleep(5)   # unit: s

    # move to the end position
    # tm_robot.move(world_point_end, move_type='PTP_T', speed=2.5, blend_mode=False)
    tm_robot.Set_position("LINE_T",world_point_end.copy())
    time.sleep(5)  # unit: s
    # time.sleep(10)

    # # move back to the finish position
    # # tm_robot.move(world_point_init, move_type='PTP_T', speed=2.5, blend_mode=False)
    tm_robot.Set_position("LINE_T",world_point_inter.copy())
    time.sleep(5)  # unit: s

    # move to initial position
    # tm_robot.move(world_point_init, move_type='PTP_T', speed=2.5, blend_mode=False)
    tm_robot.Set_position("PTP_T",world_point_fin.copy())


def click_event(event, x, y, flags, params):
    """
    The function for OpenCV click event.

    :param event: OpenCV click event.
    :param x: the clicked x value.
    :param y: the clicked y value.
    :param flags: the flags.
    :param params: the other parameters.
    """

    global frame, clicked, PX, PY
    if event == cv2.EVENT_LBUTTONDOWN:
        PX = x
        PY = y
        clicked = True


def main():
    # initiate ROS
    # rospy_init_node('TM_CONTROL')
    rclpy.init()
    # initiate TMRobot object
    tmrobot = TMRobot()

    # define window and click event
    window_name = 'Verify XYZ'
    cv2.namedWindow(window_name, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback(window_name, click_event)

    camera = Camera(PATH_CALIB_INFO, 640, 480)

    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    ret, frame = cap.read()
    
    while True:
        if ret:
            frame = cv2.putText(frame, '1. Left-click to select the point', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (36, 12, 255), 2)
            frame = cv2.putText(frame, '2. Press X to continue processing', (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (36, 12, 255), 2)
            frame = cv2.putText(frame, 'Press Q to exit', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (36, 12, 255), 2)
            if clicked:
                frame = cv2.circle(frame, (PX, PY), 2, (0, 0, 255), 2)
            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('x'):
                try:
                    print('>>>> Robot Arm Control...')
                    XYZ_ = camera.compute_XYZ(PX, PY, Z_WORKING_SPACE)
                    XYZ_ = np.squeeze(XYZ_, axis=1).tolist()
                    print(f'XYZ_: {XYZ_}')

                    WORLD_POINT_END = XYZ_ + WORLD_POINT_INIT[-3:]
                    WORLD_POINT_END[2] = Z_WORKING_SPACE + Z_OFFSET
                    print(f'WORLD_POINT_END: {WORLD_POINT_END}')

                    WORLD_POINT_INTER = WORLD_POINT_END.copy()
                    WORLD_POINT_INTER[2] = WORLD_POINT_INIT[2]
                    print(f'WORLD_POINT_INTER: {WORLD_POINT_INTER}')
                    print(f'WORLD_POINT_INIT: {WORLD_POINT_INIT}')

                    control_TM_arm(tm_robot=tmrobot, world_point_init=WORLD_POINT_INIT, world_point_inter=WORLD_POINT_INTER, world_point_end=WORLD_POINT_END, world_point_fin=WORLD_POINT_FIN)

                except :
                    pass
            elif key == ord('q'):
                print('>>>> Exit')
                break  
        else:
            break
        
        ret, frame = cap.read()
 

if __name__ == '__main__':
    main()