"""A rejected support candidate must not replace an earlier observation or trigger docking."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from household.placement import find_room_desk
from scripts.replay import execute


class Scanner:
    def __init__(self, ep):
        self.ep, self.watch = ep, ["bottle"]
        self.map = SimpleNamespace(base=lambda: np.eye(4))
        self.memory = {"bedroom/desk": {"base": [1., 1., .76]}}
    def step(self, **kwargs): pass
    def face(self, yaw): pass
    def inspect(self, name):
        self.memory["desk"] = self.memory["bedroom/desk"] = {"room_hint":"bedroom","base":[1., .2, 1.7]}
        return {"seen": True}


class PlacementSearchTest(unittest.TestCase):
    def test_whole_sweep_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            robot = Scanner(Path(d))
            before = dict(robot.memory)
            outcome = find_room_desk(robot, "bedroom")
            self.assertEqual(robot.memory, before)
            self.assertEqual(robot.watch, ["bottle"])
            commands = []
            def fake(ep, cmd):
                commands.append(cmd["skill"])
                return {"ok": True, "result": outcome}
            self.assertFalse(execute(robot.ep, [{"skill":"search","label":"desk"}], fake))
            self.assertEqual(commands, ["search"])


if __name__ == "__main__":
    unittest.main()
