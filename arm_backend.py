"""Simulated actuation for the existing manual server and the vision demo."""

import time


class MockArm:
    simulated = True
    locations = {"A1", "A2", "B1", "B2", "工作檯桌面", "交付區"}
    initial_objects = {"P01": "A1", "E01": "A2", "R01": "B1"}

    def guard(self):
        pass

    def move(self, location, point, timeout):
        if timeout < 0.15:
            raise TimeoutError("Mock motion deadline exceeded")
        time.sleep(0.15)

    def grip(self, close, timeout):
        self.move(None, None, timeout)

    def verify(self, location, sensor, timeout):
        self.move(None, None, timeout)


class VisionFakeArm(MockArm):
    """The Project A locations with classroom vision and fake TM actuation."""

    locations = {"A", "B", "C", "工作檯桌面", "左交付區", "前交付區", "右交付區"}
    initial_objects = {"P01": "A", "E01": "A", "R01": "B", "CAL01": "C"}

    def __init__(self, initial_objects=None):
        if initial_objects is not None:
            self.initial_objects = initial_objects

    def move_pick(self, grasp, point, timeout):
        self.move(None, point, timeout)
