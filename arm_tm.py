"""Feedback-checked execution of the classroom TM position and I/O calls."""

import math
import threading
import time

from tm_msgs.msg import FeedbackState
from tm_msgs.srv import SetEvent, SetIO, SetPositions

from arm_protocol import ArmError, number
from tm_gai.ROS_TMMaster import io_request, position_request
from tm_sfg import TmSfg


STANDBY_TOLERANCE_MM = 3.0
STANDBY_TOLERANCE_DEG = 3.0
PLACEMENT_HOME_MARGIN_MM = 2.0
RETURN_ENTRY_RZ_DEG = -5.0  # Keep the standby transition inside the negative sector with feedback tolerance.


def pose_is_valid(pose):
    return isinstance(pose, list) and len(pose) == 6 and all(
        number(value, -2000, 2000) for value in pose
    )


def validate_signal(signal):
    if (not isinstance(signal, dict) or signal.get("module") not in ("ee", "cb")
            or type(signal.get("pin")) is not int or not 0 <= signal["pin"] < 128
            or type(signal.get("active")) is not int or signal["active"] not in (0, 1)):
        raise ValueError("Digital input needs module ee/cb, pin, and active 0/1")


class ClassroomTM:
    simulated = False

    def __init__(self, node, config, vision):
        if vision is not None and vision.preview:
            raise ValueError("Use a complete vision configuration for TM motion")
        self.config = config
        self.destinations = config["destinations"]
        self.park_after_pick = config.get("park_after_pick", True)
        if type(self.park_after_pick) is not bool:
            raise ValueError("park_after_pick must be a boolean")
        if config.get("operator_verified") is not True:
            raise ValueError("The operator must verify the classroom configuration")
        self.initial_objects = config.get("initial_objects", {})
        sources = vision.sources if vision is not None else {}
        if (
            not isinstance(self.initial_objects, dict)
            or (vision is not None and (
                not self.initial_objects
                or any(obj not in vision.profiles or source not in sources
                       for obj, source in self.initial_objects.items())
            ))
        ):
            raise ValueError("Confirm each initial object and its calibrated source")
        self.initial_held = self.pick_lift_pose = None
        resume = config.get("resume_held")
        if resume is not None:
            if (
                not isinstance(resume, dict) or not isinstance(resume.get("object_id"), str)
                or not resume["object_id"].strip() or len(resume["object_id"]) > 128
                or not pose_is_valid(resume.get("pose"))
            ):
                raise ValueError("Configure resume_held with the confirmed held item and pose")
            self.initial_held = resume["object_id"]
            self.pick_lift_pose = tuple(resume["pose"])
        if vision is None and (self.initial_held is None or not self.destinations):
            raise ValueError("Place-only mode requires resume_held and a taught destination")
        self.resume_pending = self.initial_held is not None
        self.locations = {*sources, *self.destinations}
        if not pose_is_valid(config.get("home")):
            raise ValueError("Configure the taught home pose")
        self.return_entry_pose = [*config["home"][:5], RETURN_ENTRY_RZ_DEG]
        self.placement_x_max = config["home"][0]
        self.placement_home = [self.placement_x_max - PLACEMENT_HOME_MARGIN_MM, *config["home"][1:]]
        for name, destination in self.destinations.items():
            is_drop = self.is_drop_target(name)
            if is_drop and any(point in destination for point in ("approach", "contact")):
                raise ValueError(f"Configure either a drop pose or approach/contact for {name}")
            points = ("drop",) if is_drop else ("approach", "contact")
            for point in points:
                if not pose_is_valid(destination.get(point)):
                    raise ValueError(f"Configure taught {name} {point}")
                if destination[point][0] > self.placement_x_max:
                    raise ValueError(f"{name} {point} X exceeds Home X ({self.placement_x_max:g} mm)")
            if not is_drop and destination["approach"][2] <= destination["contact"][2]:
                raise ValueError(f"Place approach must be above contact for {name}")
            self.validate_placement_feedback(name)
        for key in ("velocity", "ptp_velocity"):
            if not number(config[key], 0.001, 1):
                raise ValueError(f"Configure a measured {key} in driver units")
        self.placement_velocity = config.get("placement_transit_velocity", config["velocity"])
        if not number(self.placement_velocity, 0.001, 1):
            raise ValueError("Configure placement transit velocity in m/s")
        if not number(config["acc_time_ms"], 1, 2000):
            raise ValueError("Configure verified controller acceleration time in ms")
        self.output = config["gripper_output"]
        output_fields = ("module", "pin", "closed_state")
        if (
            any(type(self.output.get(key)) is not int for key in output_fields)
            or self.output["module"] not in (0, 1)
            or not 0 <= self.output["pin"] < 128
            or self.output["closed_state"] not in (0, 1)
        ):
            raise ValueError("Configure the measured gripper output module, pin and polarity")
        validate_signal(config["grasp_input"])
        if vision is not None:
            yaw = config["pick_yaw_limits_deg"]
            if (not isinstance(yaw, list) or len(yaw) != 2
                    or not all(number(value, -360, 360) for value in yaw) or not yaw[0] < yaw[1]):
                raise ValueError("Configure the validated angular range for a pick")
        self.safeguard_source = config.get("safeguard_source", "ros_and_sf3")
        if self.safeguard_source not in ("ros_and_sf3", "modbus_sf3"):
            raise ValueError("safeguard_source must be ros_and_sf3 or modbus_sf3")
        sfg_host = config.get("sfg_host")
        if self.safeguard_source == "modbus_sf3" and not sfg_host:
            raise ValueError("modbus_sf3 requires the verified controller sfg_host")
        self.sfg = TmSfg(sfg_host) if sfg_host else None
        self.node = node
        self.motion = node.create_client(SetPositions, "/set_positions")
        self.io = node.create_client(SetIO, "/set_io")
        self.stop_service = node.create_client(SetEvent, "/set_event")
        self.feedback = None
        self.feedback_subscription = node.create_subscription(
            FeedbackState, "/feedback_states", self.receive_feedback, 10
        )
        self.dispatch_lock = threading.Lock()
        self.aborted = False
        self.motion_pending = False
        self.placement_active = False
        self.return_pick_active = False
        self.motion_limit_error = None
        self.stop_required = self.stop_checked = False
        self.stop_future = None

    def close(self):
        if self.sfg:
            self.sfg.close()

    def receive_feedback(self, message):
        if (self.placement_active or self.return_pick_active) and self.motion_limit_error is None:
            try:
                if self.placement_active:
                    self.check_placement_feedback(message)
                if self.return_pick_active:
                    self.check_return_feedback(message)
            except ArmError as exc:
                self.motion_limit_error = exc
        self.feedback = time.monotonic(), message

    def services_ready(self):
        clients = (self.motion, self.io, self.stop_service)
        return all(client.service_is_ready() for client in clients)

    def feedback_state(self, *, require_running=True):
        current = self.feedback
        if current is None or time.monotonic() - current[0] > 1:
            raise ArmError("ROBOT_OFFLINE", "TM feedback is missing or stale")
        _, msg = current
        if not (msg.is_svr_connected and msg.is_sct_connected and msg.is_data_table_correct):
            raise ArmError("ROBOT_OFFLINE", "TM connections or feedback table unavailable")
        if require_running:
            if msg.robot_error or msg.e_stop or msg.project_pause or not msg.project_run:
                raise ArmError("ROBOT_FAULT", "TM project or controller blocks motion")
            if self.safeguard_source == "ros_and_sf3" and msg.safetyguard_a:
                raise ArmError("ROBOT_FAULT", "TM ROS safeguard is triggered")
            if (self.placement_active or self.return_pick_active) and self.motion_limit_error is not None:
                raise self.motion_limit_error
        return current

    def available(self):
        try:
            _, feedback = self.feedback_state()
            self.check_safeguard()
            if self.resume_pending:
                self.check_resume(feedback)
        except ArmError:
            return False
        return self.services_ready()

    def guard(self):
        if not self.services_ready():
            raise ArmError("ROBOT_OFFLINE", "Required TM ROS services are unavailable")
        self.feedback_state()
        self.check_safeguard()

    def check_safeguard(self):
        if self.sfg is None:
            return
        try:
            triggered = self.sfg.read_triggered()
        except RuntimeError as exc:
            raise ArmError("ROBOT_FAULT", str(exc)) from exc
        if triggered:
            raise ArmError("ROBOT_FAULT", "External TM safeguard is triggered")

    def is_drop_target(self, location):
        return "drop" in self.destinations[location]

    def validate_placement_feedback(self, location):
        validate_signal(self.destinations[location].get("placed_input"))

    def destination_entry_pose(self, location):
        point = "drop" if self.is_drop_target(location) else "approach"
        return self.destinations[location][point]

    def check_placement_x(self, x):
        if not math.isfinite(x):
            raise ArmError("ROBOT_FEEDBACK_INVALID", "Placement requires a finite TCP X")
        if x - self.placement_x_max > 1e-6:
            raise ArmError("PLACEMENT_X_LIMIT", f"TCP X {x:.3f} mm exceeds Home X {self.placement_x_max:g} mm")

    def check_placement_feedback(self, feedback):
        if len(feedback.tool_pose) != 6:
            raise ArmError("ROBOT_FEEDBACK_INVALID", "Placement requires a TM TCP pose")
        self.check_placement_x(feedback.tool_pose[0] * 1000)

    def begin_placement(self):
        _, feedback = self.feedback_state()
        self.check_placement_feedback(feedback)
        self.motion_limit_error = None
        self.placement_active = True

    def end_placement(self):
        self.placement_active = False

    def prepare_task(self, held, command=None):
        self.guard()
        _, feedback = self.feedback_state()
        allowed_starts = [self.config["home"]]
        if held and self.pick_lift_pose is not None and command in (None, "place"):
            allowed_starts.append(self.pick_lift_pose)
        if command == "home":
            allowed_starts.extend(self.destination_entry_pose(loc) for loc in self.destinations)
        if not any(self.at_pose(feedback, pose) for pose in allowed_starts):
            raise ArmError("INVALID_STATE", "Start at a taught, stationary entry pose")
        if self.read_signal(feedback, self.config["grasp_input"]) != bool(held):
            raise ArmError("INVALID_STATE", "Gripper sensor disagrees with recorded holding state")
        if self.resume_pending:
            self.check_resume(feedback)
            self.resume_pending = False

    def check_resume(self, feedback):
        if not self.at_pose(feedback, self.pick_lift_pose):
            raise ArmError("INVALID_STATE", "TM must be stationary at the confirmed hold pose")
        if not self.read_signal(feedback, self.config["grasp_input"]):
            raise ArmError("INVALID_STATE", "The hold sensor must confirm the resumed item")

    def begin(self):
        with self.dispatch_lock:
            self.aborted = self.stop_required = self.stop_checked = False
            self.stop_future = None

    def check_interrupt(self):
        if self.aborted:
            raise ArmError("CANCELED", "Task interrupted by a control request")

    def interrupt(self, emergency=False):
        """Queue a controlled stop after any in-flight movement submission."""
        with self.dispatch_lock:
            self.aborted = True
            needs_stop = emergency or self.motion_pending
            if needs_stop and (not self.stop_required or self.stop_checked):
                self.stop_required = True
                self.stop_checked = False
                self.stop_future = None
                if self.stop_service.service_is_ready():
                    req = SetEvent.Request(func=SetEvent.Request.STOP, arg0=1)
                    self.stop_future = self.stop_service.call_async(req)

    def wait_stopped(self):
        if not self.stop_required:
            return
        try:
            deadline = time.monotonic() + 4
            future = self.stop_future
            if future is None:
                raise ArmError("STOP_UNCONFIRMED", "TM controlled-stop service is unavailable")
            while not future.done() and time.monotonic() < deadline:
                time.sleep(0.02)
            if not future.done() or future.exception() is not None or not future.result().ok:
                raise ArmError("STOP_UNCONFIRMED", "TM did not accept the controlled-stop request")
            self.wait_stable(deadline, self.at_rest, stopping=True)
            with self.dispatch_lock:
                self.motion_pending = False
        finally:
            self.stop_checked = True

    def reset(self, held):
        if held == "UNKNOWN":
            raise ArmError("INVALID_STATE", "Operator must reconcile the uncertain grasp")
        self.prepare_task(held)
        self.begin()
        self.motion_pending = False

    @staticmethod
    def at_rest(msg):
        return (
            len(msg.tcp_speed) >= 6 and len(msg.joint_vel) >= 6
            and all(math.isfinite(value) and abs(value) < 0.005 for value in msg.tcp_speed[:3])
            and all(math.isfinite(value) and abs(value) < 0.01
                    for value in (*msg.tcp_speed[3:6], *msg.joint_vel[:6]))
        )

    @classmethod
    def at_pose(cls, msg, pose):
        if not cls.at_rest(msg) or len(msg.tool_pose) != 6:
            return False
        pos = [value * 1000 for value in msg.tool_pose[:3]]
        angles = [math.degrees(value) for value in msg.tool_pose[3:]]
        return (
            math.dist(pos, pose[:3]) < STANDBY_TOLERANCE_MM
            and all(abs((a - b + 180) % 360 - 180) < STANDBY_TOLERANCE_DEG
                    for a, b in zip(angles, pose[3:]))
        )

    @staticmethod
    def read_signal(msg, signal):
        values = msg.ee_digital_input if signal["module"] == "ee" else msg.cb_digital_input
        pin = signal["pin"]
        if pin >= len(values):
            raise ArmError("ROBOT_FEEDBACK_INVALID", f"Missing TM input {signal['module']}[{pin}]")
        return values[pin] == signal["active"]

    def service(self, client, request, deadline, *, motion=False):
        with self.dispatch_lock:
            self.check_interrupt()
            self.guard()
            if time.monotonic() >= deadline:
                raise ArmError("TIMEOUT", "Deadline before dispatching the TM request")
            if motion:
                self.motion_pending = True
            future = client.call_async(request)
        while not future.done() and time.monotonic() < deadline:
            self.check_interrupt()
            self.feedback_state()
            self.check_safeguard()
            time.sleep(0.02)
        self.check_interrupt()
        if not future.done():
            raise ArmError("TIMEOUT", "No TM service response before deadline")
        if future.exception() is not None or not future.result().ok:
            raise ArmError("ROBOT_FAULT", "TM driver rejected the request")

    def wait_stable(self, deadline, condition, *, stopping=False):
        last_seen, stable_since = time.monotonic(), None
        while time.monotonic() < deadline:
            if not stopping:
                self.check_interrupt()
            seen, feedback = self.feedback_state(require_running=not stopping)
            if seen > last_seen:
                if not stopping:
                    self.check_safeguard()
                last_seen = seen
                if condition(feedback):
                    stable_since = seen if stable_since is None else stable_since
                    if seen - stable_since >= 0.3:
                        return
                else:
                    stable_since = None
            time.sleep(0.02)
        if stopping:
            raise ArmError("STOP_UNCONFIRMED", "No fresh at-rest TM feedback after stop")
        raise ArmError("TIMEOUT", "TM feedback did not confirm completion")

    def move_pose(self, pose, linear, timeout, *, transit=False):
        if self.return_pick_active:
            self.check_return_yaw(pose[5])
            if not linear:
                raise ArmError("INVALID_STATE", "Return tray requires Cartesian linear motion")
        if self.placement_active:
            self.check_placement_x(pose[0])
            if not linear:
                raise ArmError("INVALID_STATE", "Placement requires Cartesian linear motion")
        deadline = time.monotonic() + timeout
        velocity = self.config["velocity" if linear else "ptp_velocity"]
        req = position_request(
            "LINE_T" if linear else "PTP_T", pose,
            self.placement_velocity if transit else velocity,
            self.config["acc_time_ms"] / 1000,
        )
        self.service(self.motion, req, min(deadline, time.monotonic() + 2), motion=True)
        self.wait_stable(deadline, lambda msg: self.at_pose(msg, pose))
        with self.dispatch_lock:
            self.check_interrupt()
            self.motion_pending = False

    def prepare_pick(self, grasp):
        minimum, maximum = self.config["pick_yaw_limits_deg"]
        if not minimum <= grasp.contact[-1] <= maximum:
            raise ArmError("GRASP_OUT_OF_BOUNDS", "Pick yaw is outside the taught angular range")

    @staticmethod
    def check_return_yaw(yaw):
        if not math.isfinite(yaw):
            raise ArmError("ROBOT_FEEDBACK_INVALID", "Return tray requires a finite TCP Rz")
        if not -180 <= yaw <= 0:
            raise ArmError("RETURN_RZ_LIMIT", f"Return tray TCP Rz {yaw:.3f}° is outside −180° to 0°")

    def check_return_feedback(self, feedback):
        if len(feedback.tool_pose) != 6:
            raise ArmError("ROBOT_FEEDBACK_INVALID", "Return tray requires a TM TCP pose")
        yaw = math.degrees(feedback.tool_pose[5]) % 360
        # TM reports 180° as either +pi or -pi depending on Euler representation.
        if abs(yaw - 180) < 1e-6:
            yaw = -180
        elif yaw > 180:
            yaw -= 360
        elif abs(yaw) < 1e-6:
            yaw = 0
        self.check_return_yaw(yaw)

    def prepare_return_pick(self, grasp):
        for pose in (grasp.approach, grasp.contact):
            if pose is None:
                raise ArmError("CALIBRATION_UNAVAILABLE", "Return tray requires a measured grasp pose")
            self.check_return_yaw(pose[5])

    def begin_return_pick(self, timeout):
        self.move_pose(self.return_entry_pose, True, timeout)
        _, feedback = self.feedback_state()
        self.check_return_feedback(feedback)
        self.motion_limit_error = None
        self.return_pick_active = True

    def end_return_pick(self):
        self.return_pick_active = False

    def move_pick(self, grasp, point, timeout):
        self.move_pose(grasp.contact if point == "contact" else grasp.approach,
                       self.return_pick_active or point != "approach", timeout)
        if point == "retract":
            self.pick_lift_pose = grasp.approach

    def move(self, location, point, timeout):
        deadline = time.monotonic() + timeout
        if point == "home":
            if self.placement_active:
                self.move_pose(self.placement_home, True, timeout, transit=True)
            elif self.return_pick_active:
                self.move_pose(self.return_entry_pose, True, deadline - time.monotonic())
                self.end_return_pick()
                self.move_pose(self.config["home"], True, deadline - time.monotonic())
            else:
                self.move_pose(self.config["home"], False, timeout)
            return
        if point == "approach":
            _, feedback = self.feedback_state()
            if not self.at_pose(feedback, self.config["home"]):
                if self.pick_lift_pose is None or not self.at_pose(feedback, self.pick_lift_pose):
                    raise ArmError("INVALID_STATE", "Unexpected entry pose for placement")
                self.move_pose(self.config["home"], False, deadline - time.monotonic())
                self.verify(location, "grasp", deadline - time.monotonic())
            self.begin_placement()
        entry = self.destination_entry_pose(location)
        if self.is_drop_target(location):
            hover = [*entry[:2], max(entry[2], self.config["home"][2]), *entry[3:]]
            if point == "retract":
                if hover != entry:
                    self.move_pose(hover, True, deadline - time.monotonic())
                return
            self.move_pose(hover, True, deadline - time.monotonic(), transit=True)
            if hover == entry:
                return
        pose = self.destinations[location]["contact"] if point == "contact" else entry
        self.move_pose(pose, True, deadline - time.monotonic(),
                       transit=point == "approach" and not self.is_drop_target(location))

    def grip(self, close, timeout):
        state = self.output["closed_state"] if close else 1 - self.output["closed_state"]
        req = io_request(
            self.output["module"], SetIO.Request.TYPE_DIGITAL_OUT, self.output["pin"], state
        )
        self.service(self.io, req, time.monotonic() + min(timeout, 2))

    def verify(self, location, sensor, timeout):
        if sensor in ("grasp", "release"):
            signal = self.config["grasp_input"]
        else:
            signal = self.destinations[location]["placed_input"]
        expected = sensor in ("grasp", "placed")
        try:
            self.wait_stable(time.monotonic() + min(timeout, 3),
                             lambda msg: self.read_signal(msg, signal) == expected)
        except ArmError as exc:
            if exc.code != "TIMEOUT":
                raise
            placement = sensor in ("placed", "vacant")
            code = "PLACE_VERIFICATION_FAILED" if placement else "GRASP_FAILED"
            raise ArmError(code, f"TM input did not verify {sensor}") from exc
