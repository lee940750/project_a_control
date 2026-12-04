import time
from threading import Event

import cv2
import numpy as np
import pytest

from arm_backend import VisionFakeArm
from arm_protocol import ArmError
from arm_tasks import ArmTasks
from arm_vision import ClassroomVision, Frame
from arm_vision_demo import COURSE_ASSETS, DEMO_ROI, demo_vision


@pytest.mark.parametrize(("obj", "source", "label", "center", "position"), [
    ("P01", "A", "pen", (247, 244), (385, -370)),
    ("E01", "A", "eraser", (314, 282), (445, -407)),
    ("R01", "B", "ruler", (378, 241), (505, -370)),
    ("CAL01", "C", "calculator", (384, 311), (510, -436)),
])
def test_classroom_calibration_and_fake_pick(tmp_path, obj, source, label, center, position):
    overlay = tmp_path / f"{label}.png"
    vision = demo_vision(overlay)
    backend = VisionFakeArm()
    backend.park_after_pick = obj == "P01"
    history = []
    backend.move = lambda loc, point, timeout: history.append(("move", point))
    backend.grip = lambda close, timeout: history.append(("grip", close))
    backend.verify = lambda loc, sensor, timeout: history.append(("verify", sensor))
    tasks = ArmTasks(backend, vision)
    events = []
    request = dict(command="pick", object_id=obj, source_location=source)
    tasks.check(request)
    tasks.run(
        request,
        time.monotonic() + 10, Event(), lambda event, _, **fields: events.append((event, fields)),
    )
    evidence = next(fields["evidence"] for event, fields in events if event == "object_found")
    assert evidence["label"] == label
    assert evidence["center_px"] == pytest.approx(center, abs=2)
    assert evidence["grasp_pose_mm_deg"][:2] == pytest.approx(position, abs=3)
    assert tasks.held == obj
    assert tasks.objects[obj] == "GRIPPER"
    assert [step for step in history if step[0] == "grip"] == [("grip", False), ("grip", True)]
    assert [point for action, point in history if action == "move"][-1] == (
        "home" if backend.park_after_pick else "retract"
    )
    assert cv2.imread(str(overlay)).shape == (480, 640, 3)


def test_unconfigured_item_rejected_before_capture():
    vision = demo_vision()
    del vision.profiles["CAL01"]
    tasks = ArmTasks(VisionFakeArm(), vision)
    with pytest.raises(ArmError) as exc:
        tasks.check(dict(command="pick", object_id="CAL01", source_location="C"))
    assert exc.value.code == "UNCONFIGURED_OBJECT"


def test_preview_localizes_eraser_without_untaught_pose(tmp_path):
    demo = demo_vision()
    config = {
        "objects": {"E01": {"plane_z_mm": 189}},
        "sources": {"A": {"roi_px": DEMO_ROI, "xy_mm": None}},
        "max_frame_age_sec": 15,
        "calibration": COURSE_ASSETS / "calibration_info",
        "background": COURSE_ASSETS / "environment_info/bg.jpg",
    }
    overlay = tmp_path / "preview.png"
    vision = ClassroomVision(config, demo.capture, demo.detect, overlay, preview=True)
    grasp = vision.locate("E01", "A", 5)
    assert grasp.evidence["label"] == "eraser"
    assert grasp.evidence["center_xy_mm"] == pytest.approx((445, -407), abs=3)
    assert "object_axis_yaw_deg" in grasp.evidence
    assert "grasp_pose_mm_deg" not in grasp.evidence
    assert grasp.approach is grasp.contact is None
    assert overlay.is_file()
    with pytest.raises(ValueError, match="Configure the measured E01 grasp_z_mm"):
        ClassroomVision(config, demo.capture, demo.detect)


@pytest.mark.parametrize(("right_corner", "accepted"), [(463, True), (445, False)])
def test_grasp_axis_stays_inside_taught_quadrilateral(right_corner, accepted):
    demo = demo_vision()
    config = {
        "objects": {"E01": demo.profiles["E01"]},
        "sources": {"A": {
            "roi_px": DEMO_ROI,
            "workspace_corners_mm": [[425, -425, 189], [465, -425, 189],
                                     [right_corner, -395, 189], [422, -395, 189]],
        }},
        "max_frame_age_sec": 15,
        "calibration": COURSE_ASSETS / "calibration_info",
        "background": COURSE_ASSETS / "environment_info/bg.jpg",
    }
    vision = ClassroomVision(config, demo.capture, demo.detect)
    if accepted:
        assert vision.locate("E01", "A", 5).contact[0] == pytest.approx(445, abs=1)
    else:
        with pytest.raises(ArmError) as exc:
            vision.locate("E01", "A", 5)
        assert exc.value.code == "GRASP_OUT_OF_BOUNDS"


@pytest.mark.parametrize(("result", "code"), [
    ({"objects": []}, "OBJECT_NOT_FOUND"),
    ({"objects": [{"label": "pen", "bbox": [100, 100, 450, 400]}] * 2}, "AMBIGUOUS_OBJECT"),
    ({"objects": [{"label": "pen", "bbox": [100, 100, float("nan"), 400]}]}, "INVALID_DETECTION"),
    ({"objects": [{"label": "pen", "bbox": [100, 100, 80, 400]}]}, "INVALID_DETECTION"),
    ({}, "INVALID_DETECTION"),
])
def test_vision_refuses_motion_on_bad_detection(result, code):
    vision = demo_vision()
    vision.detect = lambda *_: result

    def unexpected(*_):
        pytest.fail("Vision failure attempted to move or actuate the gripper")

    backend = VisionFakeArm()
    backend.move = backend.grip = unexpected
    tasks = ArmTasks(backend, vision)
    with pytest.raises(ArmError) as exc:
        tasks.run(dict(command="pick", object_id="P01", source_location="A"),
                  time.monotonic() + 5, Event(), lambda *_args, **_fields: None)
    assert exc.value.code == code
    assert tasks.held is None
    assert tasks.objects["P01"] == "A"


def test_fails_on_unmatched_background_or_frame():
    vision = demo_vision()
    vision.capture = lambda _: Frame.capture(np.zeros((240, 320, 3), dtype=np.uint8))
    with pytest.raises(ArmError, match="640×480") as exc:
        vision.locate("P01", "A", 5)
    assert exc.value.code == "CALIBRATION_UNAVAILABLE"


def test_stale_frame_after_model_call():
    vision = demo_vision()
    frame = vision.capture(1)
    stale = Frame(frame.image, frame.frame_id, frame.observed_at, frame.captured_at - 20)
    vision.capture = lambda _: stale
    with pytest.raises(ArmError) as exc:
        vision.locate("P01", "A", 5)
    assert exc.value.code == "STALE_FRAME"


def test_cancellation_discards_completed_detection():
    vision = demo_vision()
    original = vision.detect
    canceled = Event()

    def detect_and_cancel(*args):
        canceled.set()
        return original(*args)

    vision.detect = detect_and_cancel
    events = []
    tasks = ArmTasks(VisionFakeArm(), vision)
    with pytest.raises(ArmError) as exc:
        tasks.run(
            dict(command="pick", object_id="P01", source_location="A"),
            time.monotonic() + 5, canceled,
            lambda kind, *_args, **_fields: events.append(kind),
        )
    assert exc.value.code == "CANCELED"
    assert events == ["phase_changed"]
    assert tasks.actuated is False
