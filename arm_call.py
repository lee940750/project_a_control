"""Send an arm/v1 command without an LLM and print matching ROS events."""

import argparse
import json
from pathlib import Path
import time
import uuid

import rclpy
from std_msgs.msg import String

from arm_protocol import ArmError, CONTROLS, DEMO_OBJECT_LABELS, FIELDS, PREFIX, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=FIELDS, nargs="?")
    parser.add_argument("values", nargs="*")
    parser.add_argument("--json", type=Path, help="Read a v1 request or a mock pick JSON file")
    parser.add_argument("--user-id", default="U_A")
    parser.add_argument("--timeout", type=float, default=60)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--allow-real", action="store_true",
                         help="Allow sending to a server publishing simulated=false")
    backend.add_argument("--require-real", action="store_true",
                         help="Send only to a server publishing simulated=false")
    args = parser.parse_args()
    if bool(args.command) == bool(args.json):
        parser.error("Choose a command or --json")
    try:
        if args.json:
            request = json.loads(args.json.read_text(encoding="utf-8"))
            if not isinstance(request, dict):
                raise ValueError("Expected a JSON object")
            if "action" in request or "object" in request:
                object_id = next((oid for oid, label in DEMO_OBJECT_LABELS.items()
                                  if label == request.get("object")), None)
                if (
                    args.allow_real or args.require_real
                    or set(request) - {"action", "object", "source_location"}
                    or request.get("action") != "pick" or object_id is None
                ):
                    labels = ", ".join(DEMO_OBJECT_LABELS.values())
                    raise ValueError(f"Mock JSON expects action=pick and object from: {labels}")
                request = dict(command="pick", object_id=object_id, user_id=args.user_id,
                               source_location=request.get("source_location", "A"))
                request["schema_version"] = "1.0"
            generated_timestamp = "sent_at" not in request
            request.setdefault("request_id", str(uuid.uuid4()))
            request.setdefault("sent_at", time.time())
        else:
            fields = FIELDS[args.command]
            if len(fields) != len(args.values):
                raise ValueError(f"{args.command} expects: {' '.join(fields) or '(no arguments)'}")
            generated_timestamp = True
            request = dict(
                schema_version="1.0", request_id=str(uuid.uuid4()),
                command=args.command, sent_at=time.time(), **dict(zip(fields, args.values)),
            )
            if args.command not in CONTROLS:
                request.update(user_id=args.user_id, timeout_sec=args.timeout)
        control = request.get("command") in CONTROLS
        validate(request, control)
    except (ArmError, OSError, ValueError) as exc:
        parser.error(str(exc))

    rclpy.init()
    node = rclpy.create_node("project_a_manual_call")
    terminal = {}
    states = {}

    def state(message):
        data = json.loads(message.data)
        states[data["boot_id"]] = (data, time.monotonic())

    def event(message):
        data = json.loads(message.data)
        if data.get("request_id") != request["request_id"]:
            return
        print(json.dumps(data, ensure_ascii=False), flush=True)
        if data.get("terminal"):
            terminal.update(data)

    try:
        pub = node.create_publisher(String, PREFIX + ("/control" if control else "/command"), 10)
        node.create_subscription(String, PREFIX + "/state", state, 10)
        node.create_subscription(String, PREFIX + "/event", event, 100)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not (
            pub.get_subscription_count() and states and node.count_publishers(PREFIX + "/event")
        ):
            rclpy.spin_once(node, timeout_sec=0.1)
        if not (
            pub.get_subscription_count() and states and node.count_publishers(PREFIX + "/event")
        ):
            parser.exit(1, "No arm server discovered. Check ROS_DOMAIN_ID and server startup.\n")
        if len(states) != 1 or pub.get_subscription_count() != 1:
            parser.exit(1, "Multiple arm endpoints discovered. Use a dedicated ROS domain.\n")
        arm, seen = next(iter(states.values()))
        if time.monotonic() - seen > 3:
            parser.exit(1, "No fresh arm heartbeat.\n")
        if args.require_real and arm.get("simulated") is not False:
            parser.exit(1, "This test requires a physical TM server. No request was sent.\n")
        if arm.get("simulated") is not True and not (args.allow_real or args.require_real):
            parser.exit(1, "Physical backend detected. Pass --allow-real to send the command.\n")
        if generated_timestamp:
            request["sent_at"] = time.time()
        print(f"request_id={request['request_id']}", flush=True)
        pub.publish(String(data=json.dumps(request, ensure_ascii=False)))
        deadline = time.monotonic() + (15 if control else request.get("timeout_sec", 60) + 5)
        while not terminal and rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        if not terminal:
            parser.exit(1, "No terminal event. Check state before sending another command.\n")
        return 0 if terminal.get("outcome") == "SUCCEEDED" or (
            terminal.get("event") == "control_completed" and terminal.get("outcome") is None
        ) else 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
