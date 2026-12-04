"""Project A arm/v1 commands shared by the server and manual client."""

import math

PREFIX = "/project_a/arm/v1"
RETURN_SOURCE = "工作檯桌面"
DEMO_OBJECT_LABELS = {"P01": "pen", "E01": "eraser", "R01": "ruler", "CAL01": "calculator"}
FIELDS = {
    "pick": ("object_id", "source_location"),
    "place": ("object_id", "target_location"),
    "handover": ("object_id", "source_location", "target_location"),
    "retrieve": ("object_id",),
    "home": (),
    "cancel": ("target_request_id",),
    "emergency_stop": (),
    "reset_stop": (),
    "reset_fault": (),
}
CONTROLS = ("cancel", "emergency_stop", "reset_stop", "reset_fault")
COMMANDS = ("pick", "place", "handover", "retrieve", "home")
COMMON = {"schema_version", "request_id", "command", "sent_at"}


class ArmError(RuntimeError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def number(value, minimum, maximum):
    return (
        type(value) in (int, float)
        and minimum <= value <= maximum
        and math.isfinite(value)
    )


def validate(request, control):
    if not isinstance(request, dict):
        raise ArmError("INVALID_REQUEST", "Expected a JSON object")
    if request.get("schema_version") != "1.0":
        raise ArmError("UNSUPPORTED_VERSION", "Expected schema_version 1.0")
    command = request.get("command")
    allowed = CONTROLS if control else COMMANDS
    if command not in allowed:
        raise ArmError("INVALID_COMMAND", "Unsupported command")
    required = ("request_id", *FIELDS[command])
    optional = set() if control else {"user_id", "timeout_sec"}
    if set(request) - (COMMON | set(required) | optional):
        raise ArmError("INVALID_REQUEST", "Unexpected field")
    for field in required:
        value = request.get(field)
        if not isinstance(value, str) or not value.strip() or len(value) > 128:
            raise ArmError("INVALID_REQUEST", f"Invalid {field}")
    if not number(request.get("sent_at"), 0, 1e12):
        raise ArmError("INVALID_REQUEST", "sent_at must be Unix seconds")
    if not number(request.get("timeout_sec", 60), 1, 300):
        raise ArmError("INVALID_REQUEST", "timeout_sec must be 1–300")
    user = request.get("user_id", "")
    if not isinstance(user, str) or len(user) > 64:
        raise ArmError("INVALID_REQUEST", "Invalid user_id")
