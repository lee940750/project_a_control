"""Task sequencing independent of ROS and the selected arm backend."""

import time

from arm_protocol import ArmError, RETURN_SOURCE


class ArmTasks:
    def __init__(self, backend, vision=None):
        self.backend = backend
        self.vision = vision
        self.objects = dict(backend.initial_objects)
        self.held = getattr(backend, "initial_held", None)
        if self.held is not None:
            self.objects[self.held] = "GRIPPER"
        self.owner = None
        self.actuated = False

    def check(self, request):
        command = request["command"]
        obj = request.get("object_id")
        source = request.get("source_location")
        target = request.get("target_location")
        if source is not None and self.vision is None and not self.backend.simulated:
            raise ArmError("UNCONFIGURED_SOURCE", "Pick requires a calibrated camera")
        for location in (source, target):
            if location is not None and location not in self.backend.locations:
                raise ArmError("UNKNOWN_LOCATION", f"Unknown location: {location}")
        if source is not None and self.vision and source not in self.vision.sources:
            raise ArmError("UNCONFIGURED_SOURCE", f"No calibrated camera region for {source}")
        if source is not None and self.vision and obj not in self.vision.profiles:
            raise ArmError("UNCONFIGURED_OBJECT", f"No vision profile for {obj}")
        if (
            target is not None and not self.backend.simulated
            and target not in self.backend.destinations
        ):
            raise ArmError("UNKNOWN_LOCATION", f"No taught placement point for {target}")
        if command == "place":
            if obj != self.held:
                raise ArmError("NOT_HOLDING_OBJECT", "Requested object is not held")
            if (
                self.backend.simulated and self.vision is None
                and self.owner != request.get("user_id", "")
            ):
                raise ArmError("INVALID_STATE", "Held object belongs to a different requester")
        elif self.held is not None:
            raise ArmError("GRIPPER_OCCUPIED", "Place the held object first")
        if source is not None and self.objects.get(obj) != source:
            raise ArmError("OBJECT_NOT_FOUND", "Object is not registered at the requested source")
        if source is not None and target == source:
            raise ArmError("INVALID_REQUEST", "Source and destination must differ")
        if target is not None and target in self.objects.values():
            raise ArmError("TARGET_OCCUPIED", "Destination is occupied")

    def run(self, request, deadline, canceled, emit):
        self.actuated = False
        obj = request.get("object_id")
        source = request.get("source_location")
        target = request.get("target_location")
        return_pick = source == RETURN_SOURCE and not self.backend.simulated

        def checkpoint():
            if canceled.is_set():
                raise ArmError("CANCELED", "Task was canceled")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ArmError("TIMEOUT", "Task deadline expired")
            return remaining

        def step(phase, operation, *args, actuate=False):
            remaining = checkpoint()
            emit("phase_changed", phase)
            if actuate:
                self.actuated = True
            result = operation(*args, remaining)
            checkpoint()
            return result

        if self.backend.simulated:
            self.backend.guard()
        else:
            self.backend.prepare_task(self.held, request["command"])
        if target is not None:
            step("VERIFYING_TARGET", self.backend.verify, target, "vacant")
        if source is not None:
            if self.vision:
                grasp = step("VERIFYING_SOURCE", self.vision.locate, obj, source)
                if return_pick:
                    self.backend.prepare_return_pick(grasp)
                    step("ORIENTING_AT_HOME", self.backend.begin_return_pick, actuate=True)
                    grasp = step("VERIFYING_SOURCE", self.vision.locate, obj, source)
                    self.backend.prepare_return_pick(grasp)
                elif not self.backend.simulated:
                    self.backend.prepare_pick(grasp)
                move_pick = self.backend.move_pick
                source_pose = grasp
                evidence = dict(grasp.evidence, simulated=self.backend.simulated)
            else:
                step("VERIFYING_SOURCE", self.backend.verify, source, "source")
                move_pick = self.backend.move
                source_pose = source
                evidence = {"method": "simulation"}
            emit("object_found", "VERIFYING_SOURCE", object_id=obj, location=source,
                 source_location=source, evidence=evidence)
            step("PREPARING_GRIPPER", self.backend.verify, source, "release")
            if self.vision:
                self.vision.assert_fresh(grasp)
            step("PREPARING_GRIPPER", self.backend.grip, False, actuate=True)
            step("PREPARING_GRIPPER", self.backend.verify, source, "release")
            if self.vision:
                self.vision.assert_fresh(grasp)
            step("APPROACHING_SOURCE", move_pick, source_pose, "approach", actuate=True)
            if not self.backend.simulated:
                # Contact can disturb the source even if the grasp is interrupted.
                self.objects[obj] = "UNKNOWN"
            step("DESCENDING_PICK", move_pick, source_pose, "contact", actuate=True)
            checkpoint()
            self.objects[obj] = self.held = "UNKNOWN"
            step("GRASPING", self.backend.grip, True, actuate=True)
            step("VERIFYING_GRASP", self.backend.verify, source, "grasp")
            step("LIFTING", move_pick, source_pose, "retract", actuate=True)
            step("VERIFYING_GRASP", self.backend.verify, source, "grasp")
            self.held, self.owner = obj, request.get("user_id", "")
            self.objects[obj] = "GRIPPER"
            emit("pick_completed", "LIFTING", object_id=obj, source_location=source,
                 held_object=obj)
            if return_pick or request["command"] != "pick" or getattr(self.backend, "park_after_pick", True):
                try:
                    step("RETREATING", self.backend.move, None, "home", actuate=True)
                    step("VERIFYING_GRASP", self.backend.verify, source, "grasp")
                except Exception:
                    self.objects[obj] = self.held = "UNKNOWN"
                    raise
        if target is not None:
            drop = not self.backend.simulated and self.backend.is_drop_target(target)
            if source is not None:
                step("VERIFYING_TARGET", self.backend.verify, target, "vacant")
            try:
                step("VERIFYING_GRASP", self.backend.verify, target, "grasp")
                step("MOVING_TO_TARGET", self.backend.move, target, "approach", actuate=True)
            except Exception:
                self.objects[obj] = self.held = "UNKNOWN"
                raise
            step("VERIFYING_TARGET", self.backend.verify, target, "vacant")
            try:
                if not drop:
                    step("DESCENDING_PLACE", self.backend.move, target, "contact", actuate=True)
                step("VERIFYING_GRASP", self.backend.verify, target, "grasp")
            except Exception:
                self.objects[obj] = self.held = "UNKNOWN"
                raise
            self.objects[obj] = self.held = "UNKNOWN"
            step("RELEASING", self.backend.grip, False, actuate=True)
            step("RELEASING", self.backend.verify, target, "release")
            self.held = self.owner = None
            if drop:
                # Retract above the drop point before travelling back to standby.
                step("RETREATING", self.backend.move, target, "retract", actuate=True)
                step("RETREATING", self.backend.move, None, "home", actuate=True)
            else:
                step("RETREATING", self.backend.move, target, "retract", actuate=True)
            step("VERIFYING_PLACE", self.backend.verify, target, "placed")
            self.objects[obj] = target
            emit("place_completed", "VERIFYING_PLACE", object_id=obj,
                 target_location=target, verified=True)
            if not drop:
                step("RETREATING", self.backend.move, None, "home", actuate=True)
        if request["command"] == "home":
            step("HOMING", self.backend.move, None, "home", actuate=True)
