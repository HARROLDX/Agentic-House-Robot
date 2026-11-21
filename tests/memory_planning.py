"""Exercise public discovery and time-indexed recall without a simulator."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from household.navigation import Mapping, frontier_goal
from household.robot import Robot
from household.room_priors import read_room_priors
from household.skill_programs import validate_call


class Discovery(unittest.TestCase):
    def test_room_and_object_follow_pose_correction(self):
        with TemporaryDirectory() as folder:
            robot = Robot.__new__(Robot)
            robot.ep = Path(folder)
            robot.map = Mapping([0, 0, 0])
            robot.map.raw = {1.: np.eye(4), 2.: np.eye(4)}
            robot.map.last = 1.
            robot.unfamiliar, robot.room_views, robot.room_priors = True, {}, {}
            robot.held, robot.memory, robot.rgb_seq = None, {}, 12
            self.assertEqual(robot.rooms, {})
            robot.dispatch(validate_call({"skill":"remember_room", "room":"kitchen"}))
            for stamp, x in [(1., .5), (2., 2.)]:
                robot.map.last = stamp
                robot.record_observation("cup", np.array([x, 0., .7]), np.zeros((20, 3)))
            correction = np.eye(4)
            correction[0, 3] = .2
            robot.map.corrections[1.] = correction
            result = robot.dispatch(validate_call({"skill":"recall", "label":"cup", "before":2.}))
            self.assertEqual(len(result["sightings"]), 1)
            self.assertAlmostEqual(result["sightings"][0]["xyz"][0], .7)
            self.assertAlmostEqual(robot.rooms["kitchen"][0], .2)

    def test_partial_room_priors_yield_to_later_sightings(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "rooms.json"
            path.write_text('{"study":[3,4],"living":[1,0]}')
            robot = Robot.__new__(Robot)
            robot.room_priors = read_room_priors(path)
            robot.unfamiliar, robot.room_views = True, {}
            robot.map, robot.rgb_seq = Mapping([0, 0, 0]), 1
            robot.map.last = 1.
            robot.map.raw[1.] = np.eye(4)
            self.assertEqual(robot.rooms, {"study":[3,4], "living":[1,0]})
            robot.dispatch(validate_call({"skill":"remember_room","room":"study"}))
            self.assertAlmostEqual(robot.rooms["study"][0], 0.)
            self.assertEqual(robot.rooms["living"], [1,0])
            path.write_text('{"bottle":{"xyz":[1,2,3]}}')
            with self.assertRaises(ValueError):
                read_room_priors(path)

    def test_frontier_excludes_disconnected_free_space_and_attempts(self):
        grid = Mapping([0,0,0])
        grid.raw[0.] = np.eye(4)
        grid.logodds[160:180,160:180] = -2.
        grid.logodds[190:195,190:195] = -2.
        goal = frontier_goal(grid, [])
        self.assertLess(np.max(goal), 1.)
        self.assertGreater(np.linalg.norm(frontier_goal(grid, [goal]) - goal), .5)
