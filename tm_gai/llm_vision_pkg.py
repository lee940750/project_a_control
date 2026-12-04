import os
import sys
from pathlib import Path
import signal
import cv2
import threading
from PyQt5.QtCore import QTimer, Qt, QRect, QPoint, QSize
from PyQt5.QtGui import QImage, QPixmap, QFont
from PyQt5.QtWidgets import (
    QApplication, QLabel, QVBoxLayout, QWidget, QPushButton,
    QHBoxLayout, QMessageBox, QLineEdit, QTableWidget,
    QHeaderView, QTableWidgetItem, QDialog, QRubberBand
)

import rclpy
from rclpy.node import Node
import json
import time
import numpy as np
import math

from tm_gai.detector import ContourDetector
from tm_gai.camera import Camera
from tm_gai.ROS_TMMaster import TMRobot  # TM Robot Python SDK

# --- Google Gemini SDK 與結構化輸出定義 ---
from tm_gai.vision_primitives import compute_image_difference, query_vision


# Gemini API Key
############# MANUALLY EDIT ##############

# Camera Device Index (/dev/video0 -> 0)
############# MANUALLY EDIT ##############
CAMERA_INDEX = 0

# System Prompt
############# MANUALLY EDIT ##############
SYSTEM_PROMPT = """You are a precise robotic vision assistant for object detection and localization.
Analyze the provided image and identify the target object(s) requested by the user.

Rules:
1. Return normalized 2D bounding boxes in the exact format [x_min, y_min, x_max, y_max], scaled from 0 to 1000 relative to the image width and height.
2. Tightly enclose the visible boundary of each requested object.
3. Provide a concise, clear English label for each detected object.
4. If the user asks for a specific object, only return matching instances. If no matching object is found in the image, return an empty objects list."""


# Preprocessing ROI
global GLOBAL_ROI
GLOBAL_ROI = None

# grasping variable define
global return_list
global GraspLine
return_list = []
GraspLine = [0, 0, 0, 0]

# define working space world Z
############# MANUALLY EDIT ##############
Z_WORKING_SPACE = 189

# Adjust the grasping angle
############# MANUALLY EDIT ##############
RZ_OFFSET = 0

# Real grasping height
############## MANUALLY EDIT ##############
Z_GRASP_HIGH = 168.9

# define initial world point
############# MANUALLY EDIT ##############
WORLD_POINT_INIT = [406, -164, 288, 180, 0, 90]

# Enlarge the ROI scale(Unit: pixel)
############# MANUALLY EDIT ##############
ROI_ENLARGE_SIZE = 50

def calibration_path():
    """Find the classroom calibration from the source tree or ROS installation."""
    relative = Path("gai_parameter/calibration_info")
    for root in (Path.cwd(), *Path(__file__).resolve().parents):
        candidate = root / relative
        if (candidate / "camera_matrix.npy").is_file():
            return candidate
    raise FileNotFoundError(f"Could not find {relative}")


def control_TM_arm(tm_robot, world_point_init: list, world_point_inter: list, world_point_end: list):
    """Run the classroom sequence and stop if the driver rejects a step."""
    if not world_point_end[2] < world_point_inter[2]:
        raise ValueError("Grasp height must be below the approach height")

    def move(step, motion_type, pose, delay):
        print(f"[TM] {step} {motion_type}: {pose}", flush=True)
        reply = tm_robot.Set_position(motion_type, pose.copy())
        if reply is None or not reply.ok:
            raise RuntimeError(f"TM driver rejected {step} ({motion_type})")
        time.sleep(delay)

    def grip(state, delay):
        reply = tm_robot.Set_io("MODULE_ENDEFFECTOR", "TYPE_DIGITAL_OUT", 0, state)
        if reply is None or not reply.ok:
            raise RuntimeError(f"TM driver rejected gripper {state}")
        time.sleep(delay)

    move("standby", "PTP_T", world_point_init, 5)
    grip("STATE_OFF", 1)
    move("approach", "PTP_T", world_point_inter, 2)
    move("descend", "LINE_T", world_point_end, 2)
    grip("STATE_ON", 10)
    move("lift", "LINE_T", world_point_inter, 2)
    move("return", "PTP_T", world_point_init, 2)
    grip("STATE_OFF", 2)


def get_valid_contours(contours, min_area, max_area):
    valid_ids = []
    maxarea = 0
    for i, contour in enumerate(contours):
        contour_area = cv2.contourArea(contour)
        if contour_area > maxarea:
            valid_ids = [i]
            maxarea = contour_area
    return valid_ids


def detect_contours(bg, fg, min_thresh, max_thresh, sensitivity, min_area, max_area):
    mask = compute_image_difference(bg, fg, min_thresh, max_thresh, sensitivity)
    diff = cv2.GaussianBlur(mask, (5, 5), 0)
    contours, hierarchy = cv2.findContours(diff, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_ids = get_valid_contours(contours, min_area, max_area)

    if len(contours) == 0 or len(contour_ids) == 0:
        return None, None

    centroids = []
    for idx in contour_ids:
        contour = contours[idx]
        center, size, angle = cv2.minAreaRect(contour)

        M = cv2.moments(contour)
        if M['m00'] == 0:
            continue
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])

        approx = cv2.approxPolyDP(contour, 0.01 * cv2.arcLength(contour, True), True)
        if len(approx) == 3:
            name = 'triangle'
        elif len(approx) == 4:
            name = 'rectangle'
        elif 4 < len(approx) <= 15:
            name = 'half-circle'
        elif len(approx) > 15:
            name = 'circle'
        else:
            name = ''

        centroids.append([[cx, cy], list(size), angle, name])

    if not centroids:
        return None, None

    cv2.circle(diff, (cx, cy), 10, (0, 0, 150), -1)
    return contours, centroids


class ROILabel(QLabel):
    """支援滑鼠拖曳框選 ROI 的 QLabel"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.rubber_band = QRubberBand(QRubberBand.Rectangle, self)
        self.origin = QPoint()
        self.selected_rect = QRect()

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.origin = event.pos()
            self.selected_rect = QRect(self.origin, QSize())
            self.rubber_band.setGeometry(self.selected_rect)
            self.rubber_band.show()

    def mouseMoveEvent(self, event):
        if not self.origin.isNull():
            self.selected_rect = QRect(self.origin, event.pos()).normalized().intersected(self.rect())
            self.rubber_band.setGeometry(self.selected_rect)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and not self.origin.isNull():
            self.selected_rect = QRect(self.origin, event.pos()).normalized().intersected(self.rect())
            self.rubber_band.setGeometry(self.selected_rect)


class ROISelectorDialog(QDialog):
    """純 PyQt5 ROI 框選對話框，避免 OpenCV HighGUI 與 PyQt5 衝突"""
    def __init__(self, frame_bgr):
        super().__init__()
        self.setWindowTitle("Select ROI (拖曳框選工作區域，按 Enter 或下方按鈕確認)")
        self.setWindowFlags(self.windowFlags() | Qt.WindowStaysOnTopHint)
        self.roi = None

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = frame_rgb.shape
        qimg = QImage(frame_rgb.data, w, h, ch * w, QImage.Format_RGB888)

        self.image_label = ROILabel(self)
        self.image_label.setFixedSize(w, h)
        self.image_label.setPixmap(QPixmap.fromImage(qimg))

        btn_confirm = QPushButton("Confirm ROI (Enter)", self)
        btn_confirm.setFixedHeight(40)
        btn_confirm.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        btn_confirm.clicked.connect(self.confirm_roi)

        btn_skip = QPushButton("Use Full Frame (Skip)", self)
        btn_skip.setFixedHeight(40)
        btn_skip.clicked.connect(self.skip_roi)

        btn_layout = QHBoxLayout()
        btn_layout.addWidget(btn_confirm)
        btn_layout.addWidget(btn_skip)

        layout = QVBoxLayout()
        layout.addWidget(self.image_label)
        layout.addLayout(btn_layout)
        self.setLayout(layout)

    def confirm_roi(self):
        rect = self.image_label.selected_rect
        if rect.width() > 5 and rect.height() > 5:
            self.roi = (rect.x(), rect.y(), rect.width(), rect.height())
        else:
            self.roi = None
        self.accept()

    def skip_roi(self):
        self.roi = None
        self.accept()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            self.confirm_roi()
        elif event.key() == Qt.Key_Escape:
            self.skip_roi()


class LLMVisionNode(Node):
    def __init__(self):
        super().__init__('llm_vision_pkg')

        self.declare_parameter("model_name", "gemini-3.5-flash-lite")
        self.declare_parameter("temperature", 0.0)

        self.model_name = self.get_parameter("model_name").get_parameter_value().string_value
        self.temperature = self.get_parameter("temperature").get_parameter_value().double_value

        self.system_prompt_text = SYSTEM_PROMPT.strip()
        print(f"\n[INFO] SYSTEM PROMPT:\n{self.system_prompt_text}\n", flush=True)

        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    def query_gemini_vision(self, user_prompt, frame):
        if not self.api_key:
            self.get_logger().error("Set GEMINI_API_KEY or GOOGLE_API_KEY")
            return []
        height, width = frame.shape[:2]
        results = []
        try:
            data = query_vision(
                frame, user_prompt, self.system_prompt_text, model=self.model_name,
                api_key=self.api_key, timeout=15, temperature=self.temperature,
            )
            for candidate in data["objects"]:
                x0, y0, x1, y1 = candidate["bbox"]
                scale = 1000 if max(x0, y0, x1, y1) > 1 else 1
                results.append([
                    int(x0 * width / scale), int(y0 * height / scale),
                    int(x1 * width / scale), int(y1 * height / scale),
                    candidate["label"],
                ])
        except Exception as exc:
            self.get_logger().error(f"Vision request failed ({type(exc).__name__})")
            return []
        return results


class CameraWindow(QWidget):
    def __init__(self, cap, initial_frame):
        super().__init__()

        self.setWindowTitle("Camera Viewer (Gemini Vision)")
        self.resize(1100, 920)
        self.setStyleSheet("background-color: #F0F0F0;")

        font = QFont("Arial", 12)
        self.setFont(font)

        self.llm_vision_node = LLMVisionNode()
        self.cap = cap

        self.label = QLabel(self)
        self.label.setScaledContents(True)
        self.label.setFixedSize(640, 480)
        self.label.setStyleSheet("border: 2px solid #ccc; border-radius: 10px;")

        self.label_2 = QLabel(self)
        self.label_2.setScaledContents(True)
        self.label_2.setFixedSize(640, 480)
        self.label_2.setStyleSheet("border: 2px solid #ccc; border-radius: 10px;")

        self.button = QPushButton("Background Image", self)
        self.button.clicked.connect(self.on_button_click)
        self.button.setFixedSize(450, 50)
        self.button.setStyleSheet("background-color: #4CAF50; color: white; border-radius: 5px;")

        self.table = QTableWidget(self)
        self.table.setRowCount(15)
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(["Item", "x_min", "y_min", "x_max", "y_max"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setStyleSheet("QTableWidget {background-color: white; border-radius: 10px; border: 1px solid #ccc;}")
        self.table.setFixedSize(450, 500)

        self.input_box = QLineEdit(self)
        self.input_box.setPlaceholderText("Type your message here...")
        self.input_box.setFixedSize(450, 50)
        self.input_box.setStyleSheet("background-color: white; border-radius: 5px; padding: 5px;")

        self.send_button = QPushButton("Send to Gemini", self)
        self.send_button.clicked.connect(self.on_GPTsend_click)
        self.send_button.setFixedSize(450, 50)
        self.send_button.setStyleSheet("background-color: #4CAF50; color: white; border-radius: 5px;")

        self.send_TM_button = QPushButton("TM Move!!!", self)
        self.send_TM_button.clicked.connect(self.on_TM_click)
        self.send_TM_button.setEnabled(False)
        self.grasp_plan = None
        self.send_TM_button.setFixedSize(450, 50)
        self.send_TM_button.setStyleSheet("background-color: #4CAF50; color: white; border-radius: 5px;")

        layout = QVBoxLayout()
        layout.addWidget(self.label)
        layout.addWidget(self.label_2)

        button_layout = QVBoxLayout()
        button_layout.addWidget(self.button)
        button_layout.addWidget(self.table)
        button_layout.addWidget(self.input_box)
        button_layout.addWidget(self.send_button)
        button_layout.addWidget(self.send_TM_button)

        main_layout = QHBoxLayout()
        main_layout.addLayout(layout)
        main_layout.addLayout(button_layout)

        self.setLayout(main_layout)

        self.frame_lock = threading.Lock()
        first_frame = initial_frame.copy()
        if GLOBAL_ROI is not None:
            first_frame = apply_roi_mask(first_frame, GLOBAL_ROI)

        self.latest_frame = first_frame
        self.Front_frame = first_frame.copy()

        self.timer = QTimer()
        self.timer.timeout.connect(self.capture_frame)
        self.timer.start(50)

    def capture_frame(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.resize(frame, (640, 480))
            with self.frame_lock:
                self.latest_frame = frame
                if GLOBAL_ROI is not None:
                    self.latest_frame = apply_roi_mask(self.latest_frame, GLOBAL_ROI)

            self.update_frame()

    def update_frame(self):
        global return_list, GraspLine

        if self.latest_frame is not None and self.Front_frame is not None:
            frame_front = compute_image_difference(self.latest_frame, self.Front_frame, 60, 255, 22)

            label_width = self.label.width()
            label_height = self.label.height()

            frame_resized = cv2.resize(self.latest_frame, (label_width, label_height))
            frame_front = cv2.resize(frame_front, (label_width, label_height))

            for i in return_list:
                x1, y1, x2, y2 = i[0], i[1], i[2], i[3]

                x3 = max(0, x1 - ROI_ENLARGE_SIZE)
                y3 = max(0, y1 - ROI_ENLARGE_SIZE)
                x4 = min(639, x2 + ROI_ENLARGE_SIZE)
                y4 = min(479, y2 + ROI_ENLARGE_SIZE)

                cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (255, 0, 0), 1)
                cv2.rectangle(frame_resized, (x3, y3), (x4, y4), (0, 255, 0), 1)

                text = i[4]
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.5
                font_color = (0, 0, 255)
                thickness = 1
                line_type = cv2.LINE_AA
                (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
                tx2 = x1 + text_width
                cv2.rectangle(frame_resized, (x1, y1 - text_height), (tx2, y1 + baseline), (255, 255, 255), thickness=cv2.FILLED)
                cv2.putText(frame_resized, text, (x1, y1), font, font_scale, font_color, thickness, line_type)

            cv2.line(frame_front, (GraspLine[0], GraspLine[1]), (GraspLine[2], GraspLine[3]), (0, 255, 0), 2)
            cv2.line(frame_resized, (GraspLine[0], GraspLine[1]), (GraspLine[2], GraspLine[3]), (0, 255, 0), 2)

            frame_resized = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            frame_front = cv2.cvtColor(frame_front, cv2.COLOR_GRAY2RGB)

            h, w, ch = frame_resized.shape
            qimg = QImage(frame_resized.data, w, h, ch * w, QImage.Format_RGB888)

            h, w, ch = frame_front.shape
            qimg_front = QImage(frame_front.data, w, h, ch * w, QImage.Format_RGB888)

            self.label.setPixmap(QPixmap.fromImage(qimg))
            self.label_2.setPixmap(QPixmap.fromImage(qimg_front))

    def on_button_click(self):
        ret, frame = self.cap.read()
        if ret:
            frame = cv2.resize(frame, (640, 480))
            with self.frame_lock:
                if GLOBAL_ROI is not None:
                    frame = apply_roi_mask(frame, GLOBAL_ROI)
                self.Front_frame = frame
            self.clear_grasp()

    def clear_grasp(self):
        global GraspLine
        self.grasp_plan = None
        GraspLine = [0, 0, 0, 0]
        self.send_TM_button.setEnabled(False)

    def on_GPTsend_click(self):
        global return_list, GraspLine
        self.clear_grasp()
        return_list = []
        self.table.clearContents()
        user_prompt = self.input_box.text().strip()
        if not user_prompt:
            QMessageBox.warning(self, "Warning", "Please enter a prompt before sending.")
            return

        with self.frame_lock:
            if self.latest_frame is None or self.Front_frame is None:
                QMessageBox.warning(self, "Warning", "Capture an image and empty background first.")
                return
            frame = self.latest_frame.copy()
            background = self.Front_frame.copy()

        return_list = self.llm_vision_node.query_gemini_vision(user_prompt, frame) or []
        for row, box in enumerate(return_list[:self.table.rowCount()]):
            for column, value in enumerate((box[4], *box[:4])):
                self.table.setItem(row, column, QTableWidgetItem(str(value)))

        if len(return_list) != 1:
            if return_list:
                message = "Several objects detected. Ask Gemini for one specific object."
            else:
                message = "No object detected. Check the prompt and camera image."
            QMessageBox.warning(self, "Grasp unavailable", message)
            self.update_frame()
            return

        x0, y0, x1, y1, _ = return_list[0]
        height, width = frame.shape[:2]
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            QMessageBox.warning(self, "Grasp unavailable", "The detection box is invalid.")
            return
        left, top = max(0, x0 - ROI_ENLARGE_SIZE), max(0, y0 - ROI_ENLARGE_SIZE)
        right, bottom = min(width, x1 + ROI_ENLARGE_SIZE), min(height, y1 + ROI_ENLARGE_SIZE)
        window = np.s_[top:bottom, left:right]
        _, centroids = detect_contours(background[window], frame[window], 60, 255, 22, 10, 1e12)
        if not centroids:
            QMessageBox.warning(
                self, "Grasp unavailable", "Capture Background Image with the object removed, "
                "then put it back and detect it again."
            )
            return

        (cx, cy), (side1, side2), angle, _ = centroids[0]
        cx, cy = cx + left, cy + top
        if not (x0 <= cx < x1 and y0 <= cy < y1):
            QMessageBox.warning(self, "Grasp unavailable", "Foreground and detection box disagree.")
            return
        wrist_angle = 90 - angle if side1 < side2 else -angle
        try:
            camera = Camera(calibration_path(), width, height)
            xyz = camera.compute_XYZ(cx, cy, Z_WORKING_SPACE).reshape(3)
            if not np.isfinite(xyz).all():
                raise ValueError("Camera projection returned non-finite coordinates")
            contact = [*xyz[:2].tolist(), Z_GRASP_HIGH, *WORLD_POINT_INIT[-3:]]
            contact[-1] += wrist_angle + RZ_OFFSET
            approach = contact.copy()
            approach[2] = WORLD_POINT_INIT[2]
            if contact[2] >= approach[2]:
                raise ValueError("Grasp height must be below the approach height")
        except (AssertionError, OSError, ValueError, IndexError, cv2.error, np.linalg.LinAlgError) as exc:
            print(f"[TM] Grasp calibration failed: {exc}", flush=True)
            QMessageBox.warning(self, "Grasp unavailable", f"Camera calibration failed: {exc}")
            return

        angle_rad = math.radians(wrist_angle)
        dx, dy = 50 * math.sin(angle_rad), 50 * math.cos(angle_rad)
        GraspLine = [int(cx - dx), int(cy - dy), int(cx + dx), int(cy + dy)]
        self.grasp_plan = approach, contact
        print(f"[TM] Grasp ready. Approach {approach}; descend {contact}", flush=True)
        self.send_TM_button.setEnabled(True)
        self.update_frame()

    def on_TM_click(self):
        if self.grasp_plan is None:
            QMessageBox.warning(self, "Grasp unavailable", "Locate a single target first.")
            return
        approach, contact = self.grasp_plan
        self.clear_grasp()
        tmrobot = None
        try:
            tmrobot = TMRobot()
            control_TM_arm(tmrobot, WORLD_POINT_INIT, approach, contact)
        except (RuntimeError, ValueError) as exc:
            print(f"[TM] Motion stopped: {exc}", flush=True)
            QMessageBox.warning(self, "TM Move failed", str(exc))
        finally:
            if tmrobot is not None:
                tmrobot.destroy_node()

    def closeEvent(self, event):
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        self.llm_vision_node.destroy_node()
        event.accept()


def apply_roi_mask(frame, roi):
    x, y, w, h = roi
    mask = np.zeros_like(frame)
    mask[y:y + h, x:x + w] = frame[y:y + h, x:x + w]
    return mask


def main(args=None):
    # 讓終端機 Ctrl+C 可以直接中斷 PyQt5 主程式，不留殘留程序鎖住相機
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    rclpy.init(args=args)

    print(f"[INFO] Opening /dev/video{CAMERA_INDEX}...", flush=True)
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
    if not cap.isOpened():
        print(f"❌ 無法開啟相機", flush=True)
        rclpy.shutdown()
        return

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    print("[INFO] Reading initial frame...", flush=True)
    frame = None
    for _ in range(10):
        ret, tmp = cap.read()
        if ret and tmp is not None:
            frame = cv2.resize(tmp, (640, 480))
            break
        time.sleep(0.1)

    if frame is None:
        print("❌ 相機已開啟但無法讀取影像", flush=True)
        cap.release()
        rclpy.shutdown()
        return

    app = QApplication(sys.argv)

    # 先彈出純 PyQt5 的 ROI 框選視窗
    global GLOBAL_ROI
    roi_dialog = ROISelectorDialog(frame)
    roi_dialog.exec_()
    GLOBAL_ROI = roi_dialog.roi
    print("Selected ROI:", GLOBAL_ROI, flush=True)

    # 框選完成後啟動主畫面
    window = CameraWindow(cap, frame)
    window.show()

    exit_code = app.exec_()
    rclpy.shutdown()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()