"""Isolated ROS/SQLite smoke test with a fake TM driver and model tool call."""

from concurrent.futures import Future
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import uuid

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from tm_msgs.msg import FeedbackState
from tm_msgs.srv import SetEvent, SetIO, SetPositions

from arm_node import ArmNode
from arm_protocol import RETURN_SOURCE
from arm_tm import ClassroomTM
from arm_vision import SourceVision
from arm_vision_demo import demo_vision
from project_a_llm.chat_core import run_turn
from project_a_llm.chat_node import ChatNode
from project_a_llm.inventory import initialize, seed_objects
from project_a_llm.state_node import StateNode
from project_a_llm.workbench_layout import DEMO_USERS, WORKTOP
from tm_gai.ROS_TMMaster import position_request


HOME = [406, -164, 288, 180, 0, 90]
PLACE = [370, -220, 170, 180, 0, 90]
DROP = [370, -220, 195, 180, 0, 90]
HOLD = [421, -446, 288, 180, 0, 154]


def ros_pose(pose):
    return list(position_request("PTP_T", pose, 0.1, 0.2).positions)


class FakeDriver(Node):
    def __init__(self, release_pose, *, exceed_limit=False, return_yaw_fault=False):
        super().__init__("isolated_fake_tm_driver")
        self.position = ros_pose(HOME)
        self.release_pose = ros_pose(release_pose) if release_pose is not None else None
        self.held = self.placed = 0
        self.calls = []
        self.move_targets = []
        self.exceed_limit = exceed_limit
        self.return_yaw_fault = return_yaw_fault
        self.feedback = self.create_publisher(FeedbackState, "/feedback_states", 10)
        self.create_service(SetPositions, "/set_positions", self.move)
        self.create_service(SetIO, "/set_io", self.grip)
        self.create_service(SetEvent, "/set_event", self.stop)
        self.create_timer(0.03, self.report)

    def move(self, req, res):
        assert req.fine_goal and req.blend_percentage == 0
        self.position = list(req.positions)
        self.calls.append(("move", req.motion_type))
        self.move_targets.append(list(self.position))
        if self.exceed_limit and self.held and req.motion_type == SetPositions.Request.LINE_T:
            self.position[0] = (HOME[0] + 1) / 1000
        if self.return_yaw_fault and len(self.move_targets) == 2:
            self.position[5] = math.radians(1)
        res.ok = True
        return res

    def grip(self, req, res):
        if self.position == self.release_pose and self.held and not req.state:
            self.placed = 1
        self.held = int(req.state)
        self.calls.append(("grip", self.held))
        res.ok = True
        return res

    def stop(self, req, res):
        self.calls.append(("stop", req.func))
        res.ok = True
        return res

    def report(self):
        self.feedback.publish(FeedbackState(
            is_svr_connected=True, is_sct_connected=True, is_data_table_correct=True,
            project_run=True, tool_pose=self.position, tcp_speed=[0.0] * 6,
            joint_vel=[0.0] * 6, ee_digital_input=[self.held, self.placed],
        ))


class Model:
    def __init__(self, action):
        self.action = action
        self.sent = False

    def stream(self, *_):
        if self.sent:
            return dict(role="assistant", content="已收到回執")
        self.sent = True
        return dict(role="assistant", content="", tool_calls=[
            dict(function=dict(name="workbench_action", arguments=self.action))
        ])


def controller(node, vision, resumed=False, drop=False, target=WORKTOP):
    destination = {"placed_input": {"module": "ee", "pin": 1, "active": 1}}
    if drop:
        destination["drop"] = DROP
    else:
        destination.update(approach=[*PLACE[:2], 288, *PLACE[3:]], contact=PLACE)
    config = {
        "operator_verified": True, "initial_objects": {"P01": "A"}, "home": HOME,
        "park_after_pick": False,
        "velocity": 0.1, "ptp_velocity": 0.2, "acc_time_ms": 200,
        "pick_yaw_limits_deg": [-90, 90],
        "gripper_output": {"module": 1, "pin": 0, "closed_state": 1},
        "grasp_input": {"module": "ee", "pin": 0, "active": 1},
        "destinations": {target: destination},
    }
    if resumed:
        config["resume_held"] = {"object_id": "E01", "pose": HOLD}
    return ClassroomTM(node, config, vision)


def current_location(database, obj="P01"):
    with sqlite3.connect(database) as db:
        return db.execute("SELECT location FROM objects WHERE object_id=?", (obj,)).fetchone()[0]


def check_case(database, case):
    drop = case in ("single-point-drop", "occupied-workbench", "unconfirmed-drop")
    exceeds_limit = case == "placement-limit-stop"
    resumed = case == "resumed-place" or drop or exceeds_limit
    occupied = case == "occupied-workbench"
    unconfirmed = case == "unconfirmed-drop"
    handover = case == "jarvis-handover"
    retrieve = case in ("retrieve", "retrieve-invalid-yaw", "retrieve-yaw-stop")
    obj, name = ("E01", "橡皮擦") if resumed else ("P01", "筆")
    if resumed:
        with sqlite3.connect(database) as db:
            db.execute("UPDATE objects SET location='GRIPPER' WHERE object_id=?", (obj,))
    rclpy.init(args=["--ros-args", "-p", f"db_path:={database}", "-p",
                     "arm_tracking:=true", "-p", "arm_backend:=v1_real"])
    driver = FakeDriver(None if unconfirmed else (DROP if drop else PLACE),
                        exceed_limit=exceeds_limit, return_yaw_fault=case == "retrieve-yaw-stop")
    if resumed:
        driver.position = ros_pose(HOLD)
        driver.held = 1
        driver.placed = int(occupied)
    state = StateNode()
    vision = None if resumed else demo_vision()
    if retrieve:
        return_view = demo_vision()
        return_view.sources = {RETURN_SOURCE: return_view.sources["A"]}
        return_view.profiles[obj]["yaw_center_deg"] = -90
        if case == "retrieve-invalid-yaw":
            normal_locate = return_view.locate

            def outside_return_rz(*args):
                grasp = normal_locate(*args)
                return replace(grasp, approach=(*grasp.approach[:5], 25),
                               contact=(*grasp.contact[:5], 25))

            return_view.locate = outside_return_rz
        vision = SourceVision({"storage": vision, "return_tray": return_view})
    if handover:
        locate = vision.locate

        def outside_home_x(*args):
            grasp = locate(*args)
            return replace(grasp, approach=(421, *grasp.approach[1:]), contact=(421, *grasp.contact[1:]))

        vision.locate = outside_home_x
    arm = ArmNode(lambda node: controller(node, vision, resumed, drop,
                                         target="A" if retrieve else WORKTOP), vision)
    chat = ChatNode()
    nodes = (driver, state, arm, chat)
    executor = SingleThreadedExecutor()
    events = []
    chat.create_subscription(
        String, "/project_a/arm/v1/event", lambda msg: events.append(json.loads(msg.data)), 100
    )
    for node in nodes:
        executor.add_node(node)
    result = Future()

    def run():
        def turn(text, action):
            label = f"classroom-smoke-{action}"
            args = dict(action=action, item=name, person="@me",
                        location=WORKTOP if action == "place" else "")
            return run_turn(
                Model(args), [], text, "U_A", False,
                lambda args, actor: chat.query(args, actor, text, label), lambda *a, **k: None,
            )[-1]["content"]

        def control(command):
            rid = str(uuid.uuid4())
            chat.arm_v1.control.publish(String(data=json.dumps(dict(
                schema_version="1.0", command=command, request_id=rid, sent_at=time.time(),
            ))))
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                answer = next(
                    (e for e in events if e["request_id"] == rid and e["terminal"]), None
                )
                if answer:
                    assert answer["event"] == "control_completed", answer
                    assert answer["outcome"] == "SUCCEEDED", answer
                    return
                time.sleep(.05)
            raise AssertionError(f"No terminal {command} event")

        try:
            if retrieve:
                def send_return():
                    rid = str(uuid.uuid4())
                    request = dict(schema_version="1.0", command="retrieve", request_id=rid,
                                   sent_at=time.time(), object_id=obj, user_id="U_A")
                    chat.arm_v1.command.publish(String(data=json.dumps(request)))
                    deadline = time.monotonic() + 12
                    while time.monotonic() < deadline:
                        matching = [e for e in events if e["request_id"] == rid]
                        if matching and matching[-1]["terminal"]:
                            return matching
                        time.sleep(.05)
                    raise AssertionError("No terminal retrieve event")

                denied = send_return()
                assert denied[-1]["error"]["code"] == "DATABASE_SOURCE_CONFLICT"
                assert not driver.calls and current_location(database, obj) == "A"
                with sqlite3.connect(database) as db:
                    db.execute("UPDATE objects SET location=? WHERE object_id=?", (RETURN_SOURCE, obj))
                returned = send_return()
                accepted = next(e for e in returned if e["event"] == "accepted")
                assert accepted["requested_command"] == "retrieve" and accepted["command"] == "handover"
                assert accepted["request"]["source_location"] == RETURN_SOURCE
                assert accepted["request"]["target_location"] == "A"
                if case != "retrieve":
                    assert returned[-1]["error"]["code"] == "RETURN_RZ_LIMIT"
                    assert not driver.held and not driver.placed
                    if case == "retrieve-invalid-yaw":
                        assert not driver.calls
                    else:
                        assert ("stop", SetEvent.Request.STOP) in driver.calls
                    assert current_location(database, obj) == RETURN_SOURCE
                    assert with_physical_receipt(database) == 0
                    result.set_result(None)
                    return
                found = next(e for e in returned if e["event"] == "object_found")
                assert found["evidence"]["camera"] == "return_tray"
                tray_moves = driver.move_targets[:5]
                assert all(-math.pi <= pose[5] <= 0 for pose in tray_moves)
                assert tray_moves[0] == tray_moves[-1] == ros_pose(arm.backend.return_entry_pose)
                assert driver.move_targets[5] == ros_pose(HOME)
                assert [motion for kind, motion in driver.calls if kind == "move"][:6] == [
                    SetPositions.Request.LINE_T] * 6
                assert returned[-1]["outcome"] == "SUCCEEDED" and not driver.held
                assert current_location(database, obj) == "A" and with_physical_receipt(database) == 1
                result.set_result(None)
                return
            if exceeds_limit:
                assert "未全部完成" in turn("把橡皮擦放到工作檯桌面", "place")
                assert driver.held and not driver.placed
                assert ("stop", SetEvent.Request.STOP) in driver.calls
                assert any(e.get("error", {}).get("code") == "PLACEMENT_X_LIMIT"
                           for e in events if isinstance(e.get("error"), dict))
                assert with_physical_receipt(database) == 0
                result.set_result(None)
                return
            if occupied:
                assert "未全部完成" in turn("把橡皮擦放到工作檯桌面", "place")
                assert current_location(database, obj) == "GRIPPER"
                assert driver.held and not driver.calls
                assert with_physical_receipt(database) == 0
                result.set_result(None)
                return
            if unconfirmed:
                assert "未全部完成" in turn("把橡皮擦放到工作檯桌面", "place")
                assert not driver.held and current_location(database, obj) == "UNKNOWN"
                assert not any(e["event"] == "place_completed" for e in events)
                assert with_physical_receipt(database) == 0
                result.set_result(None)
                return
            if resumed:
                assert WORKTOP in turn("把橡皮擦放到工作檯桌面", "place")
                linear = ("move", SetPositions.Request.LINE_T)
                assert driver.calls == [
                    ("move", SetPositions.Request.PTP_T),  # Hold pose to standby.
                    linear, linear,
                    ("grip", 0),
                    linear, linear,
                ]
                assert all(pose[0] <= ros_pose(HOME)[0] for pose in driver.move_targets[1:])
                if drop:
                    hover = ros_pose([*DROP[:2], HOME[2], *DROP[3:]])
                    assert driver.move_targets[1:4] == [hover, ros_pose(DROP), hover]
                    assert not any(e["phase"] == "DESCENDING_PLACE" for e in events)
            elif handover:
                assert WORKTOP in turn("幫我把筆拿到桌面", "pick")
                assert any(
                    e.get("command") == "handover" and e.get("outcome") == "SUCCEEDED"
                    for e in events
                )
                assert driver.move_targets[2][0] > ros_pose(HOME)[0]
                assert driver.move_targets[3] == ros_pose(HOME)
                assert all(pose[0] <= ros_pose(HOME)[0] for pose in driver.move_targets[4:])
                assert all(kind != "move" or motion == SetPositions.Request.LINE_T
                           for kind, motion in driver.calls[-5:])
            else:
                with sqlite3.connect(database) as db:
                    db.execute("UPDATE objects SET location='B' WHERE object_id='P01'")
                denied = chat.arm_v1.execute(
                    [dict(command="pick", object_id="P01", source_location="A")],
                    "U_A", "conflicting-source", lambda *a, **k: None, backend="v1_real",
                )
                assert denied["execution"] == "incomplete", denied
                assert denied["receipts"][0]["error"] == "DATABASE_SOURCE_CONFLICT", denied
                assert not driver.calls and current_location(database) == "B"
                with sqlite3.connect(database) as db:
                    db.execute("UPDATE objects SET location='A' WHERE object_id='P01'")
                time.sleep(.3)
                if chat.arm_v1.snapshot()["state"] == "FAULT":
                    control("reset_fault")
                    time.sleep(.2)
                assert "保持夾持" in turn("只夾起筆，先保持夾持", "pick_only")
                assert current_location(database) == "GRIPPER"
                assert driver.held and not driver.placed
                assert driver.position != ros_pose(HOME)
                # Give Chat the idle heartbeat after the commit of the pick.
                time.sleep(0.2)
                control("emergency_stop")
                assert driver.held
                control("reset_stop")
                time.sleep(.2)
                assert WORKTOP in turn("把筆放到工作檯桌面", "place")
            assert current_location(database, obj) == WORKTOP
            assert not driver.held and driver.placed
            assert [value for kind, value in driver.calls if kind == "grip"] == (
                [0] if resumed else [0, 1, 0]
            )
            assert with_physical_receipt(database) == (1 if resumed or handover else 2)
            result.set_result(None)
        except Exception as exc:
            result.set_exception(exc)

    worker = None
    deadline = time.monotonic() + 25
    try:
        while time.monotonic() < deadline and not result.done():
            executor.spin_once(timeout_sec=0.05)
            idle = chat.arm_v1.snapshot().get("state") == "IDLE"
            if worker is None and idle and state.arm_boot == arm.boot:
                worker = threading.Thread(target=run, daemon=True)
                worker.start()
        result.result(timeout=0)
    finally:
        executor.shutdown()
        for node in nodes:
            node.destroy_node()
        state.db.close()
        rclpy.try_shutdown()


def with_physical_receipt(database):
    with sqlite3.connect(database) as db:
        rows = db.execute("SELECT receipt FROM arm_receipts WHERE terminal=1")
        receipts = [json.loads(row[0]) for row in rows]
    return sum(
        receipt["execution"] == "completed" and receipt["physical_completion"] is True
        and receipt["simulated"] is False for receipt in receipts
    )


def main():
    os.environ.update(ROS_DOMAIN_ID="110", ROS_LOCALHOST_ONLY="1")
    with tempfile.TemporaryDirectory(prefix="classroom-arm-") as folder:
        source = Path(folder) / "initial.sqlite3"
        with sqlite3.connect(source) as db:
            db.row_factory = sqlite3.Row
            initialize(db)
            db.executemany("INSERT INTO users VALUES (?,?,?)", DEMO_USERS)
            seed_objects(db)
        for name in (
            "pick-then-place", "jarvis-handover", "resumed-place", "single-point-drop",
            "occupied-workbench", "unconfirmed-drop", "placement-limit-stop", "retrieve",
            "retrieve-invalid-yaw", "retrieve-yaw-stop",
        ):
            database = Path(folder) / (name + ".sqlite3")
            with sqlite3.connect(source) as original, sqlite3.connect(database) as copy:
                original.backup(copy)
            check_case(database, name)
            print(f"{name}: SQLite and fake TM feedback verified", flush=True)


if __name__ == "__main__":
    main()
