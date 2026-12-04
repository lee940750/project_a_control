"""Offline scene for the workbench inventory with recorded-format detections."""

from pathlib import Path

import cv2

from arm_vision import ClassroomVision, Frame


COURSE_ASSETS = Path(__file__).resolve().parents[2] / "gai_parameter"
DEMO_ROI = [148, 185, 346, 322]
DEMO_SOURCES = {
    "A": {"roi_px": DEMO_ROI, "xy_mm": [290, -443, 476, -316]},
    "B": {"roi_px": [351, 220, 460, 266], "xy_mm": [475, -401, 620, -339]},
    "C": {"roi_px": [351, 269, 460, 353], "xy_mm": [475, -481, 620, -383]},
}
DEMO_OBJECTS = {
    "P01": ("pen", "A", (201, 216, 294, 272), 3),
    "E01": ("eraser", "A", (298, 269, 330, 296), 1.15),
    "R01": ("ruler", "B", (354, 235, 402, 247), 4),
    "CAL01": ("calculator", "C", (367, 283, 401, 340), 1.1),
}


def demo_vision(overlay=None):
    background = COURSE_ASSETS / "environment_info/bg.jpg"
    image = cv2.imread(str(background))
    if image is None:
        raise ValueError(f"Missing demo background {background}")
    cv2.line(image, (207, 222), (287, 265), (10, 10, 10), 8, cv2.LINE_AA)
    cv2.rectangle(image, (301, 272), (326, 292), (50, 70, 140), -1)
    cv2.rectangle(image, (356, 237), (399, 244), (20, 20, 20), -1)
    cv2.rectangle(image, (369, 285), (398, 337), (25, 45, 65), -1)
    boxes = {label: (source, box) for label, source, box, _ in DEMO_OBJECTS.values()}

    def recorded_result(_image, label, _timeout):
        source, (x0, y0, x1, y1) = boxes[label]
        left, top, right, bottom = DEMO_SOURCES[source]["roi_px"]
        width, height = right - left, bottom - top
        return {"objects": [{
            "label": label,
            "bbox": [
                1000 * (x0 - left) / width, 1000 * (y0 - top) / height,
                1000 * (x1 - left) / width, 1000 * (y1 - top) / height,
            ],
        }]}

    demo_profile = {
        "plane_z_mm": 189, "grasp_z_mm": 168.9, "approach_z_mm": 288,
        "roll_deg": 180, "pitch_deg": 0, "yaw_offset_deg": 0, "yaw_center_deg": 0,
    }
    return ClassroomVision(
        {
            "calibration": COURSE_ASSETS / "calibration_info",
            "background": background,
            "max_frame_age_sec": 15,
            "sources": DEMO_SOURCES,
            "objects": {
                obj: dict(demo_profile, label=label, min_aspect=aspect)
                for obj, (label, _, _, aspect) in DEMO_OBJECTS.items()
            },
        },
        lambda _timeout: Frame.capture(image.copy()),
        recorded_result, overlay,
    )
