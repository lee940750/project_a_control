"""Locate a configured object on a new classroom frame without starting the Qt UI."""

from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import threading
import time
import uuid

import cv2
import numpy as np

from arm_protocol import ArmError, number
from tm_gai.camera import Camera
from tm_gai.vision_primitives import compute_image_difference, query_vision


# Keep existing pen and eraser configuration files usable.
LEGACY_OBJECT_PROFILES = {"P01": ("pen", 3), "E01": ("eraser", 1.15)}
CALIBRATION_SIZE = (640, 480)
POSE_FIELDS = (
    "grasp_z_mm", "approach_z_mm", "roll_deg", "pitch_deg", "yaw_offset_deg", "yaw_center_deg",
)
SYSTEM_PROMPT = (
    "Identify every visible instance of the exact requested object class in this image. "
    "Use the requested class name as the label. Return one tight bounding box per instance "
    "in [x_min, y_min, x_max, y_max] order, normalized to 0–1000 with respect to this image. "
    "If there are no matching objects, return an empty objects array."
)


@dataclass(frozen=True)
class Frame:
    image: np.ndarray
    frame_id: str
    observed_at: float
    captured_at: float

    @classmethod
    def capture(cls, image):
        return cls(image, str(uuid.uuid4()), time.time(), time.monotonic())


@dataclass(frozen=True)
class Grasp:
    approach: tuple | None
    contact: tuple | None
    frame: Frame
    evidence: dict


class SourceVision:
    """Use the calibrated camera assigned to the request's source location."""

    def __init__(self, views):
        self.views = views
        self.sources = {}
        self.profiles = {}
        self.camera_for_source = {}
        for name, view in views.items():
            for source in view.sources:
                if source in self.camera_for_source:
                    raise ValueError(f"Source {source} is assigned to multiple cameras")
                self.camera_for_source[source] = name
            self.sources.update(view.sources)
            self.profiles.update(view.profiles)
        self.preview = any(view.preview for view in views.values())

    def locate(self, obj, source, timeout):
        if source not in self.camera_for_source:
            raise ArmError("UNCONFIGURED_SOURCE", f"No calibrated camera region for {source}")
        name = self.camera_for_source[source]
        grasp = self.views[name].locate(obj, source, timeout)
        return replace(grasp, evidence=dict(grasp.evidence, camera=name))

    def assert_fresh(self, grasp):
        self.views[grasp.evidence["camera"]].assert_fresh(grasp)


class LiveCamera:
    """One reader continuously drains the camera and provides a post-request frame."""

    def __init__(self, device):
        self.device = device
        self.condition = threading.Condition()
        self.closed = threading.Event()
        self.latest = self.error = None
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        cap = None
        try:
            cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
            if not cap.isOpened():
                raise OSError(f"Cannot open camera {self.device}")
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, CALIBRATION_SIZE[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CALIBRATION_SIZE[1])
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while not self.closed.is_set():
                started = time.monotonic()
                ok, image = cap.read()
                if not ok:
                    raise OSError(f"Cannot read camera {self.device}")
                frame = Frame(image, str(uuid.uuid4()), time.time(), started)
                with self.condition:
                    self.latest = frame
                    self.condition.notify_all()
        except (OSError, cv2.error) as exc:
            with self.condition:
                self.error = str(exc)
                self.latest = None
                self.condition.notify_all()
        finally:
            if cap is not None:
                cap.release()

    def capture(self, timeout):
        started = time.monotonic()
        with self.condition:
            while not self.error and not self.closed.is_set():
                if self.latest is not None and self.latest.captured_at > started:
                    return self.latest
                remaining = started + min(timeout, 2) - time.monotonic()
                if remaining <= 0:
                    break
                self.condition.wait(remaining)
        raise ArmError("CAMERA_TIMEOUT", self.error or "No new camera frame arrived")

    def close(self):
        self.closed.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=2)


class GeminiDetector:
    def __init__(self, model):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Configure the Gemini model name")
        self.model = model
        self.api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY in the environment")

    def __call__(self, image, label, timeout):
        try:
            return query_vision(
                image, f"Find every {label}.", SYSTEM_PROMPT, model=self.model,
                api_key=self.api_key, timeout=min(timeout, 10),
            )
        except TimeoutError as exc:
            raise ArmError("VISION_TIMEOUT", "Gemini did not respond before its deadline") from exc
        except ValueError as exc:
            raise ArmError("INVALID_DETECTION", "Gemini did not return the expected JSON") from exc
        except Exception as exc:
            # SDK error text can include credentials and request data.
            problem = type(exc).__name__
            raise ArmError("VISION_UNAVAILABLE", f"Gemini request failed ({problem})") from exc


def normalized_box(result, label, roi):
    objects = result.get("objects") if isinstance(result, dict) else None
    if not isinstance(objects, list):
        raise ArmError("INVALID_DETECTION", "Expected an objects array from Gemini")
    left, top, right, bottom = roi
    boxes = []
    for candidate in objects:
        if not isinstance(candidate, dict) or candidate.get("label") != label:
            raise ArmError("INVALID_DETECTION", f"Expected candidates labeled {label}")
        box = candidate.get("bbox")
        if not isinstance(box, list) or len(box) != 4 or not all(
            number(value, 0, 1000) for value in box
        ):
            raise ArmError("INVALID_DETECTION", "Invalid normalized Gemini box")
        x0, y0, x1, y1 = box
        width, height = right - left, bottom - top
        if not 0 < x0 < x1 < 1000 or not 0 < y0 < y1 < 1000:
            raise ArmError("INVALID_DETECTION", "Reversed box or target clipped by source ROI")
        pixels = (
            left + math.floor(x0 * width / 1000), top + math.floor(y0 * height / 1000),
            left + math.ceil(x1 * width / 1000), top + math.ceil(y1 * height / 1000),
        )
        if min(pixels[2] - pixels[0], pixels[3] - pixels[1]) < 3:
            raise ArmError("INVALID_DETECTION", "Gemini box is too small for a grasp")
        boxes.append(pixels)
    if not boxes:
        raise ArmError("OBJECT_NOT_FOUND", f"No {label} found in the requested source")
    if len(boxes) != 1:
        raise ArmError("AMBIGUOUS_OBJECT", f"Found {len(boxes)} {label} candidates in the source")
    return boxes[0]


def object_axis(background, frame, box, roi, label, min_aspect):
    """Select one complete foreground contour aligned with the Gemini box."""
    x0, y0, x1, y1 = box
    # Include a small margin around the model box to recover the full object boundary.
    left, top = max(roi[0], x0 - 12), max(roi[1], y0 - 12)
    right, bottom = min(roi[2], x1 + 12), min(roi[3], y1 + 12)
    window = np.s_[top:bottom, left:right]
    mask = compute_image_difference(background[window], frame[window], 0, 255, 22)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    clipped = False
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 40:
            continue
        (cx, cy), (width, height), angle = cv2.minAreaRect(contour)
        cx, cy = cx + left, cy + top
        if not x0 <= cx < x1 or not y0 <= cy < y1:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w == right - left or y + h == bottom - top:
            clipped = True
            continue
        length, thickness = max(width, height), min(width, height)
        if thickness < 3 or length / thickness < min_aspect or area < 0.65 * length * thickness:
            continue
        inside = (
            (contour[:, 0, 0] + left >= x0) & (contour[:, 0, 0] + left < x1)
            & (contour[:, 0, 1] + top >= y0) & (contour[:, 0, 1] + top < y1)
        )
        if np.count_nonzero(inside) < 0.6 * len(contour):
            continue
        theta = math.radians(angle + (90 if height > width else 0))
        dx, dy = 0.4 * length * math.cos(theta), 0.4 * length * math.sin(theta)
        candidates.append(((cx, cy), ((cx - dx, cy - dy), (cx + dx, cy + dy))))
    if len(candidates) > 1 or (candidates and clipped):
        raise ArmError("AMBIGUOUS_GRASP", "Overlapping or multiple foreground grasp candidates")
    if not candidates:
        message = f"No complete {label} contour inside the detection box"
        raise ArmError("GRASP_NOT_LOCALIZED", message)
    return candidates[0]


class ClassroomVision:
    def __init__(self, config, capture, detect, overlay=None, *, preview=False):
        self.capture = capture
        self.detect = detect
        self.overlay = overlay
        self.preview = preview
        self.sources = config["sources"]
        configured_profiles = config.get("objects")
        if configured_profiles is None:
            configured_profiles = {"P01": config["pen"]}
        if not isinstance(configured_profiles, dict) or not configured_profiles:
            raise ValueError("Configure at least one object profile")
        self.profiles = {}
        self.max_age = config["max_frame_age_sec"]
        if not number(self.max_age, 1, 30):
            raise ValueError("max_frame_age_sec must be between 1 and 30")
        for obj, profile in configured_profiles.items():
            if not isinstance(obj, str) or not obj.strip() or not isinstance(profile, dict):
                raise ValueError(f"Invalid object profile: {obj}")
            default_label, default_aspect = LEGACY_OBJECT_PROFILES.get(obj, (None, None))
            label = profile.get("label", default_label)
            if not isinstance(label, str) or not label.strip() or len(label) > 100:
                raise ValueError(f"Configure the vision label for {obj}")
            min_aspect = profile.get("min_aspect", default_aspect)
            if not number(min_aspect, 1, 100):
                raise ValueError(f"Configure the minimum contour aspect ratio for {obj}")
            for key in ("plane_z_mm", *POSE_FIELDS):
                value = profile.get(key)
                if preview and key in POSE_FIELDS and value is None:
                    continue
                if not number(value, -2000, 2000):
                    raise ValueError(f"Configure the measured {obj} {key}")
            contact_z, approach_z = profile.get("grasp_z_mm"), profile.get("approach_z_mm")
            if contact_z is not None and approach_z is not None and contact_z >= approach_z:
                raise ValueError(f"The {obj} approach must be above the grasp height")
            self.profiles[obj] = dict(
                profile, label=label.strip().casefold(), min_aspect=min_aspect
            )
        self.source_footprints = {}
        for name, source in self.sources.items():
            roi = source["roi_px"]
            bounds = source.get("xy_mm")
            if not isinstance(roi, list) or len(roi) != 4 or any(
                type(value) is not int for value in roi
            ):
                raise ValueError(f"Configure the pixel ROI for {name}")
            x0, y0, x1, y1 = roi
            if not (0 <= x0 < x1 <= CALIBRATION_SIZE[0] and 0 <= y0 < y1 <= CALIBRATION_SIZE[1]):
                raise ValueError(f"ROI for {name} is outside the calibrated image")
            corners = source.get("workspace_corners_mm")
            if corners is not None:
                if bounds is not None:
                    raise ValueError(f"Use one workspace boundary for {name}")
                if not isinstance(corners, list) or len(corners) != 4 or not all(
                    isinstance(corner, list) and len(corner) == 3
                    and all(number(coord, -2000, 2000) for coord in corner)
                    for corner in corners
                ):
                    raise ValueError(f"Configure four measured XYZ workspace corners for {name}")
                xy = np.array([corner[:2] for corner in corners], dtype=np.float32)
                if not cv2.isContourConvex(xy) or cv2.contourArea(xy) == 0:
                    raise ValueError(f"List the four distinct workspace corners for {name} in perimeter order")
                self.source_footprints[name] = xy
                continue
            if preview and bounds is None:
                continue
            if not isinstance(bounds, list) or len(bounds) != 4 or not all(
                number(value, -2000, 2000) for value in bounds
            ) or not (bounds[0] < bounds[2] and bounds[1] < bounds[3]):
                raise ValueError(f"Configure the measured XY bounds for {name}")
        try:
            self.background = cv2.imread(str(config["background"]))
            self.validate_image(self.background)
            self.camera = Camera(Path(config["calibration"]), *CALIBRATION_SIZE)
            image_center = CALIBRATION_SIZE[0] / 2, CALIBRATION_SIZE[1] / 2
            for profile in self.profiles.values():
                self.project(image_center, profile["plane_z_mm"])
        except ArmError as exc:
            raise ArmError("CALIBRATION_UNAVAILABLE", str(exc)) from exc
        except (
            AssertionError, OSError, ValueError, IndexError, cv2.error, np.linalg.LinAlgError
        ) as exc:
            raise ArmError("CALIBRATION_UNAVAILABLE", f"Cannot load calibration: {exc}") from exc

    @staticmethod
    def validate_image(image):
        if image is None or image.shape != (*reversed(CALIBRATION_SIZE), 3):
            raise ArmError("CALIBRATION_UNAVAILABLE", "Image must match the 640×480 calibration")

    def project(self, pixel, plane_z):
        intrinsic = self.camera.intrinsic
        # The classroom solvePnP used mat_cam_new and distortion on the recorded raw pixels.
        ideal = cv2.undistortPoints(
            np.array(pixel, dtype=np.float64).reshape(1, 1, 2),
            intrinsic.mat_cam_new, intrinsic.dist_coeff, P=intrinsic.mat_cam_new,
        )[0, 0]
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            try:
                xyz = self.camera.compute_XYZ(*ideal, plane_z).reshape(3)
            except (FloatingPointError, ValueError) as exc:
                raise ArmError("CALIBRATION_UNAVAILABLE", "Cannot intersect the plane") from exc
        depth = (self.camera.extrinsic.mat_R @ xyz)[2] + self.camera.extrinsic.tvec1[2, 0]
        if not np.isfinite(xyz).all() or not np.isfinite(depth) or depth <= 0:
            raise ArmError("CALIBRATION_UNAVAILABLE", "Projection is outside the camera plane")
        return tuple(float(value) for value in xyz)

    def assert_fresh(self, grasp):
        if time.monotonic() - grasp.frame.captured_at > self.max_age:
            raise ArmError("STALE_FRAME", "The grasp was computed from an expired frame")

    def locate(self, obj, source, timeout):
        if obj not in self.profiles:
            raise ArmError("UNCONFIGURED_OBJECT", f"No vision profile for {obj}")
        if source not in self.sources:
            raise ArmError("UNCONFIGURED_SOURCE", f"No calibrated camera region for {source}")
        profile = self.profiles[obj]
        label = profile["label"]
        plane_z = profile["plane_z_mm"]
        deadline = time.monotonic() + timeout
        frame = self.capture(timeout)
        self.validate_image(frame.image)
        left, top, right, bottom = roi = self.sources[source]["roi_px"]
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ArmError("TIMEOUT", "Deadline expired after capturing the image")
        result = self.detect(frame.image[top:bottom, left:right], label, remaining)
        box = normalized_box(result, label, roi)
        center, axis = object_axis(self.background, frame.image, box, roi, label,
                                   profile["min_aspect"])
        midpoint = self.project(center, plane_z)
        x, y, _ = midpoint
        start, end = (self.project(pixel, plane_z) for pixel in axis)
        bounds = self.sources[source].get("xy_mm")
        footprint = self.source_footprints.get(source)
        points = (midpoint, start, end)
        if footprint is not None:
            inside = all(cv2.pointPolygonTest(footprint, (px, py), False) > 0 for px, py, _ in points)
        elif bounds is not None:
            xmin, ymin, xmax, ymax = bounds
            inside = all(xmin < px < xmax and ymin < py < ymax for px, py, _ in points)
        else:
            inside = True
        if not inside:
            raise ArmError("GRASP_OUT_OF_BOUNDS", f"Projected {label} is outside the source workspace")
        yaw = math.degrees(math.atan2(end[1] - start[1], end[0] - start[0]))
        evidence = dict(
            method="gemini_opencv_tm_calibration", label=label, bbox_px=box,
            center_px=center, axis_endpoints_px=axis, frame_id=frame.frame_id,
            observed_at=frame.observed_at, center_xy_mm=(x, y),
            object_axis_yaw_deg=(yaw + 90) % 180 - 90,
        )
        contact = approach = None
        if (bounds is not None or footprint is not None) and all(
            profile.get(key) is not None for key in POSE_FIELDS
        ):
            reference = profile["yaw_center_deg"]
            wrist_yaw = (yaw + profile["yaw_offset_deg"] - reference + 90) % 180 - 90 + reference
            rotation = (profile["roll_deg"], profile["pitch_deg"], wrist_yaw)
            contact = (x, y, profile["grasp_z_mm"], *rotation)
            approach = (x, y, profile["approach_z_mm"], *rotation)
            evidence["grasp_pose_mm_deg"] = contact
        grasp = Grasp(approach, contact, frame, evidence)
        self.assert_fresh(grasp)
        if self.overlay:
            canvas = frame.image.copy()
            start_px, end_px, center_px = (tuple(map(round, p)) for p in (*axis, center))
            cv2.rectangle(canvas, box[:2], box[2:], (0, 200, 120), 1)
            cv2.line(canvas, start_px, end_px, (0, 180, 255), 2)
            cv2.circle(canvas, center_px, 4, (0, 0, 255), -1)
            if not cv2.imwrite(str(self.overlay), canvas):
                raise ArmError("OVERLAY_WRITE_FAILED", "Could not save the grasp overlay")
        return grasp
