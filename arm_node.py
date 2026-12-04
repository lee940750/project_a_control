"""Project A arm/v1 ROS node for the classroom vision pipeline."""

import argparse
from collections import OrderedDict
import json
from pathlib import Path
import signal
import threading
import time
import uuid

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from arm_backend import MockArm, VisionFakeArm
from arm_protocol import ArmError, PREFIX, RETURN_SOURCE, validate
from arm_tasks import ArmTasks


PHASE_COUNTS = {"pick": 13, "place": 11, "handover": 25, "home": 1}


class ArmNode(Node):
    def __init__(self, backend_factory, vision=None):
        super().__init__("project_a_arm")
        self.backend = backend_factory(self)
        self.tasks = ArmTasks(self.backend, vision)
        self.simulated = self.backend.simulated
        self.inventory = None
        try:
            from workbench_interfaces.srv import Inventory
        except ImportError:
            pass  # Standalone simulation does not require the workbench package.
        else:
            self.inventory = self.create_client(Inventory, "/project_a/workbench/inventory")
        if not self.simulated:
            from workbench_interfaces.srv import ArmAuthorize

            self.authorization = self.create_client(
                ArmAuthorize, "/project_a/workbench/arm_authorize"
            )
        self.lock = threading.RLock()
        self.boot = str(uuid.uuid4())
        self.seq = 0
        self.mode = self.phase = "IDLE" if self.simulated else "OFFLINE"
        self.active = self.worker = self.last_request = self.error = None
        self.pending_controls = []
        self.stopping = False
        self.progress = None
        self.cancel = threading.Event()
        self.records = OrderedDict()
        self.events = self.create_publisher(String, PREFIX + "/event", 100)
        self.states = self.create_publisher(
            String, PREFIX + "/state",
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.create_subscription(String, PREFIX + "/command", self.command, 10)
        self.create_subscription(String, PREFIX + "/control", self.control, 10)
        self.create_timer(0.1, self.heartbeat)

    @staticmethod
    def publish(publisher, data):
        publisher.publish(String(data=json.dumps(data, ensure_ascii=False)))

    def envelope(self):
        return dict(schema_version="1.0", boot_id=self.boot, seq=self.seq,
                    timestamp=time.time(), simulated=self.simulated,
                    state=self.mode, phase=self.phase)

    def refresh_online(self):
        if not self.simulated and self.mode in ("OFFLINE", "IDLE"):
            ready = self.backend.available() and self.authorization.service_is_ready()
            self.mode = self.phase = "IDLE" if ready else "OFFLINE"

    def heartbeat(self):
        with self.lock:
            self.refresh_online()
            self.publish(self.states, dict(
                self.envelope(), active_request_id=self.active and self.active["request_id"],
                active_request=self.active, command=self.active and self.active["command"],
                held_object=self.tasks.held, error=self.error, last_request=self.last_request,
                progress=self.progress, frame_id="tm_base" if not self.simulated else "workbench",
                objects=dict(self.tasks.objects),
            ))

    def emit(self, kind, rid, terminal=False, remember=True, **fields):
        self.seq += 1
        event = dict(self.envelope(), event=kind, request_id=rid, terminal=terminal, **fields)
        if remember and rid in self.records:
            self.records[rid][1] = event
        self.publish(self.events, event)

    def receive(self, msg, control):
        rid = ""
        with self.lock:
            try:
                try:
                    request = json.loads(msg.data)
                except ValueError as exc:
                    raise ArmError("INVALID_JSON", str(exc)) from exc
                if isinstance(request, dict) and isinstance(request.get("request_id"), str):
                    rid = request["request_id"]
                validate(request, control)
                if rid in self.records:
                    original, event = self.records[rid]
                    if original != request:
                        raise ArmError("ID_CONFLICT", "ID already used with different content")
                    if event is not None:
                        self.publish(self.events, dict(event, replayed=True))
                    return
                command = request["command"]
                request_age = time.time() - request["sent_at"]
                if command != "emergency_stop" and not -2 <= request_age <= 10:
                    raise ArmError("STALE_REQUEST", "sent_at outside permitted window")
                if len(self.records) >= 1024:
                    protected = {item["request_id"] for item in self.pending_controls}
                    if self.active:
                        protected.add(self.active["request_id"])
                    victim = next((key for key in self.records if key not in protected), None)
                    if victim is None:
                        raise ArmError("BUSY", "Too many outstanding controls")
                    del self.records[victim]
                self.records[rid] = [request, None]
                if control:
                    self.run_control(request)
                    return
                self.refresh_online()
                if self.mode != "IDLE":
                    code = {"BUSY": "BUSY", "ESTOP": "STOP_LATCHED",
                            "OFFLINE": "ROBOT_OFFLINE"}.get(self.mode, "FAULT_LATCHED")
                    raise ArmError(code, f"Arm is {self.mode}")
                if command != "retrieve":
                    self.tasks.check(request)
                self.cancel.clear()
                self.stopping = False
                if not self.simulated:
                    self.backend.begin()
                self.active = request
                self.mode, self.phase, self.error = "BUSY", "VALIDATING", None
                self.progress = 0.0
                if command != "retrieve":
                    self.emit("accepted", rid, command=command, request=request)
                deadline = time.monotonic() + request.get("timeout_sec", 60)
                self.worker = threading.Thread(target=self.execute, args=(request, deadline))
                self.worker.start()
            except ArmError as exc:
                self.emit("rejected", rid, terminal=True, remember=exc.code != "ID_CONFLICT"
                          and rid in self.records and self.records[rid][1] is None,
                          error=dict(code=exc.code, message=str(exc)))

    def command(self, msg):
        self.receive(msg, False)

    def control(self, msg):
        self.receive(msg, True)

    def run_control(self, request):
        command = request["command"]
        if command in ("cancel", "emergency_stop"):
            emergency = command == "emergency_stop"
            if not emergency and (
                not self.active or request["target_request_id"] != self.active["request_id"]
            ):
                raise ArmError("NOT_ACTIVE", "Target request is not active")
            self.pending_controls.append(request)
            self.cancel.set()
            self.stopping |= emergency
            if not self.simulated:
                self.backend.interrupt(emergency)
            if emergency:
                self.mode = "ESTOP"
                self.error = dict(code="EMERGENCY_STOP", message="Software stop latched")
            if self.active is None and len(self.pending_controls) == 1:
                self.phase = "ESTOP"
                self.worker = threading.Thread(target=self.complete_idle_stop)
                self.worker.start()
            return
        expected = "ESTOP" if command == "reset_stop" else "FAULT"
        if self.active or self.pending_controls or self.mode != expected:
            raise ArmError("INVALID_STATE", f"{command} requires settled state {expected}")
        if not self.simulated:
            if "UNKNOWN" in self.tasks.objects.values():
                raise ArmError("INVALID_STATE", "Reconcile uncertain locations before restarting")
            self.backend.reset(self.tasks.held)
        elif self.tasks.held == "UNKNOWN":
            # Fake actuator state has no independent sensor. Restart the demo world.
            raise ArmError("INVALID_STATE", "Restart the mock arm to reconcile the mock world")
        self.mode = self.phase = "IDLE"
        self.error = None
        self.control_completed(request, None)

    def control_completed(self, request, error):
        self.emit(
            "control_completed", request["request_id"], terminal=True,
            command=request["command"], held_object=self.tasks.held,
            outcome="FAILED" if error else "SUCCEEDED", error=error,
        )

    def stop_feedback(self):
        if not self.simulated:
            try:
                self.backend.wait_stopped()
            except Exception as exc:
                return dict(code="STOP_UNCONFIRMED", message=str(exc))
        return None

    def complete_idle_stop(self):
        error = self.stop_feedback()
        with self.lock:
            if error:
                self.error = error
            self.finish_controls(error)

    def finish_controls(self, error):
        for request in self.pending_controls:
            self.control_completed(request, error)
        self.pending_controls.clear()
        self.heartbeat()

    def authorize(self, request, deadline):
        from workbench_interfaces.srv import ArmAuthorize

        check_deadline = min(deadline, time.monotonic() + 3)
        message = ArmAuthorize.Request(boot_id=self.boot, request_json=json.dumps(request))
        while not self.cancel.is_set() and time.monotonic() < check_deadline:
            future = self.authorization.call_async(message)
            while (
                not future.done() and not self.cancel.is_set()
                and time.monotonic() < check_deadline
            ):
                self.cancel.wait(0.02)
            if not future.done():
                self.authorization.remove_pending_request(future)
                break
            response = future.result()
            if response.ok:
                return
            if response.error != "PENDING":
                raise ArmError("INVENTORY_REJECTED", response.error)
            self.cancel.wait(0.1)
        if self.cancel.is_set():
            raise ArmError("CANCELED", "Task canceled before Inventory authorization")
        raise ArmError("INVENTORY_TIMEOUT", "State did not authorize this request before motion")

    def resolve_retrieve(self, request, deadline):
        vision = self.tasks.vision
        if vision is None or RETURN_SOURCE not in vision.sources:
            raise ArmError("UNCONFIGURED_SOURCE", "Configure the return tray camera")
        if self.inventory is None or not self.inventory.service_is_ready():
            raise ArmError("INVENTORY_UNAVAILABLE", "Return requires the workbench Inventory service")
        obj = request["object_id"]
        query = self.inventory.srv_type.Request(action="objects", item=obj,
                                               text=f"查詢 {obj}", user_id=request.get("user_id", ""))
        read_deadline = min(deadline, time.monotonic() + 4)
        pending = self.inventory.call_async(query)
        while not pending.done() and time.monotonic() < read_deadline and not self.cancel.wait(.05):
            pass
        if self.cancel.is_set():
            pending.cancel()
            raise ArmError("CANCELED", "Return canceled before Inventory planning")
        if not pending.done():
            pending.cancel()
            raise ArmError("INVENTORY_TIMEOUT", "Inventory did not return the assigned storage location")
        try:
            response = pending.result()
            objects = json.loads(response.result_json)["objects"] if response.ok else []
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise ArmError("INVENTORY_UNAVAILABLE", "Inventory returned invalid object data") from exc
        if not response.ok:
            raise ArmError("INVENTORY_REJECTED", response.error)
        if (not isinstance(objects, list) or len(objects) != 1 or not isinstance(objects[0], dict)
                or objects[0].get("object_id") != obj):
            raise ArmError("OBJECT_NOT_FOUND", f"Inventory has no unique record for {obj}")
        item = objects[0]
        if item.get("location") != RETURN_SOURCE:
            raise ArmError("DATABASE_SOURCE_CONFLICT", f"Register {obj} at {RETURN_SOURCE} before retrieval")
        home = item.get("home_location")
        if not isinstance(home, str) or not home.strip() or home == RETURN_SOURCE:
            raise ArmError("UNKNOWN_LOCATION", f"Inventory has no storage location for {obj}")
        return dict(request, command="handover", source_location=RETURN_SOURCE, target_location=home)

    def execute(self, request, deadline):
        rid = request["request_id"]
        obj = request.get("object_id")
        phase_count = 0

        def progress(kind, phase, **fields):
            nonlocal phase_count
            with self.lock:
                # A stop can arrive while Gemini or a TM service is still returning.
                if self.cancel.is_set():
                    raise ArmError("CANCELED", "Task was interrupted")
                self.phase = phase
                if kind == "phase_changed":
                    phase_count += 1
                    self.progress = min(0.95, phase_count / PHASE_COUNTS[request["command"]])
                    fields["progress"] = self.progress
                if kind in ("pick_completed", "place_completed"):
                    fields["physical_verified"] = not self.simulated
                self.emit(kind, rid, **fields)

        error = None
        self.tasks.actuated = False
        try:
            if request["command"] == "retrieve":
                planned = self.resolve_retrieve(request, deadline)
                with self.lock:
                    if self.cancel.is_set():
                        raise ArmError("CANCELED", "Return canceled before dispatch")
                    # Inventory is authoritative when a user has manually registered a return.
                    previous = self.tasks.objects.get(obj)
                    self.tasks.objects[obj] = RETURN_SOURCE
                    try:
                        self.tasks.check(planned)
                    except ArmError:
                        if previous is None:
                            self.tasks.objects.pop(obj)
                        else:
                            self.tasks.objects[obj] = previous
                        raise
                    self.active = request = planned
                    self.emit("accepted", rid, command="handover", request=request, requested_command="retrieve")
            if not self.simulated:
                self.authorize(request, deadline)
            self.tasks.run(request, deadline, self.cancel, progress)
        except Exception as exc:
            default_code = "TIMEOUT" if isinstance(exc, TimeoutError) else "ROBOT_FAULT"
            code = getattr(exc, "code", default_code)
            error = dict(code=code, message=str(exc))

        with self.lock:
            if error and not self.simulated:
                self.backend.interrupt()
        # Waiting in the worker leaves ROS feedback callbacks available.
        stop_error = self.stop_feedback()
        while True:
            with self.lock:
                # A stop arriving during finalization must also be verified.
                wait_for_stop = (
                    not self.simulated and self.backend.stop_required
                    and not self.backend.stop_checked
                )
                if not wait_for_stop:
                    self.finish_task(request, obj, error, stop_error)
                    return
            stop_error = self.stop_feedback()

    def finish_task(self, request, obj, error, stop_error):
        rid = request["request_id"]
        if self.stopping:
            outcome = "STOPPED"
            self.mode = "ESTOP"
            error = stop_error or dict(code="EMERGENCY_STOP", message="Software stop latched")
        elif stop_error:
            outcome = "FAILED"
            self.mode, error = "FAULT", stop_error
        elif self.cancel.is_set():
            outcome = "CANCELED"
            self.mode = "FAULT" if self.tasks.actuated and not self.simulated else "IDLE"
            error = dict(code="CANCELED", message="Task canceled")
        elif error:
            outcome, self.mode = "FAILED", "IDLE" if request["command"] == "retrieve" else "FAULT"
        else:
            outcome, self.mode = "SUCCEEDED", "IDLE"
        if not self.simulated:
            self.backend.end_placement()
            self.backend.end_return_pick()
        self.error = error
        self.last_request = dict(request_id=rid, outcome=outcome, error=error)
        self.emit("task_completed", rid, terminal=True, outcome=outcome,
                  command=request["command"], object_id=obj, error=error,
                  held_object=self.tasks.held, object_location=self.tasks.objects.get(obj),
                  physical_completion=outcome == "SUCCEEDED" and not self.simulated)
        self.active = self.progress = None
        if self.mode in ("IDLE", "ESTOP"):
            self.phase = self.mode
        self.finish_controls(stop_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--vision-demo", action="store_true", help="Offline frame, recorded boxes and fake TM"
    )
    mode.add_argument("--vision-config", type=Path, help="Live vision configuration")
    mode.add_argument("--place-config", type=Path, help="Placement configuration for a held item")
    parser.add_argument("--overlay", type=Path, help="Save the most recent grasp image")
    parser.add_argument(
        "--enable-motion", action="store_true", help="Operator enables classroom TM motion"
    )
    args = parser.parse_args()
    config_path = args.vision_config or args.place_config
    if args.enable_motion and not config_path:
        parser.error("--enable-motion requires --vision-config or --place-config")
    if args.place_config and not args.enable_motion:
        parser.error("--place-config requires --enable-motion")

    # Keep the executor available for controlled-stop feedback during shutdown.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = vision = config = None
    cameras = []
    try:
        if config_path:
            with config_path.open(encoding="utf-8") as stream:
                config = json.load(stream)
            if args.enable_motion and config["tm"].get("operator_verified") is not True:
                raise ValueError("Operator verification is required before enabling motion")
        if args.vision_demo:
            from arm_vision_demo import demo_vision

            vision = demo_vision(args.overlay)
        elif args.vision_config:
            from arm_vision import ClassroomVision, GeminiDetector, LiveCamera, SourceVision

            detector = GeminiDetector(config["model"])
            configured = config.get("cameras", {"primary": config})
            if not isinstance(configured, dict) or not configured:
                raise ValueError("Configure at least one camera")
            views = {}
            for name, settings in configured.items():
                view = dict(settings)
                view.setdefault("max_frame_age_sec", config["max_frame_age_sec"])
                for field in ("background", "calibration"):
                    view[field] = args.vision_config.parent / view[field]
                camera = LiveCamera(view["camera_device"])
                cameras.append(camera)
                views[name] = ClassroomVision(
                    view, camera.capture, detector, args.overlay, preview=not args.enable_motion
                )
            vision = SourceVision(views) if "cameras" in config else views["primary"]

        def make_backend(owner):
            if args.enable_motion:
                from arm_tm import ClassroomTM

                return ClassroomTM(owner, config["tm"], vision)
            if vision:
                registered = config["tm"]["initial_objects"] if config else None
                return VisionFakeArm(registered)
            return MockArm()

        node = ArmNode(make_backend, vision)
        node.get_logger().info("Fake TM ready" if node.simulated else "Classroom TM mode enabled")
        rclpy.spin(node)
    except (ArmError, OSError, KeyError, TypeError, ValueError) as exc:
        parser.exit(2, f"Arm configuration unavailable: {exc}\n")
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        for camera in cameras:
            camera.close()
        if node and node.worker and node.worker.is_alive():
            node.cancel.set()
            if not node.simulated:
                node.backend.interrupt()
            while node.worker.is_alive() and rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.05)
            node.worker.join()
        if node:
            if not node.simulated:
                node.backend.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
