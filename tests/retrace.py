"""Retracing a real prior pose must not turn into unrestricted point driving."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from household.retrace import retrace_options, retrace_recent, retrace_waypoint


class CenterApproachTest(unittest.TestCase):
    def test_adjacent_safe_cell_preserves_requested_center_tolerance(self):
        from household.navigation import room_approach
        mapping = Mock()
        target = np.array([-6., .1])
        path = np.array([[1., .4], [-5.9, .1]])
        mapping.route.side_effect = [RuntimeError("goal outside reachable footprint"), path]
        route, goal, tol = room_approach(mapping, target, True)
        np.testing.assert_array_equal(route, path)
        np.testing.assert_array_equal(goal, path[-1])
        self.assertLessEqual(np.linalg.norm(goal - target) + tol, .20 + 1e-9)


class RetraceTest(unittest.TestCase):
    def setUp(self):
        poses = {}
        for stamp, x in enumerate((2., 1., 1.04, .22, 0.), start=1):
            pose = np.eye(4)
            pose[0, 3] = x
            poses[stamp] = pose
        self.robot = SimpleNamespace(
            held=None, tuck_empty=Mock(),
            map=SimpleNamespace(raw=poses, last=5, base=lambda stamp=5: poses[stamp]))

    def test_rejects_requests_before_moving(self):
        for stamp in (1, 2.5, 5, True, float("nan")):
            with self.assertRaises((RuntimeError, ValueError)):
                retrace_waypoint(self.robot, stamp)
        self.robot.held = "apple"
        with self.assertRaises(RuntimeError):
            retrace_waypoint(self.robot, 2)
        self.robot.tuck_empty.assert_not_called()

    def test_reusable_retreat_binds_the_waypoint_in_the_current_episode(self):
        with patch("household.retrace.short_approach"):
            outcome = retrace_recent(self.robot)
        self.assertEqual(outcome["stamp"], 4)
        self.assertEqual(outcome["xy"], [.22, 0.])
        self.robot.tuck_empty.assert_called_once()

    def test_lists_distinct_observed_poses_and_propagates_lidar_stop(self):
        self.assertEqual([item["stamp"] for item in retrace_options(self.robot)["options"]], [2, 4])
        with patch("household.retrace.short_approach", side_effect=RuntimeError("blocked")):
            with self.assertRaisesRegex(RuntimeError, "blocked"):
                retrace_waypoint(self.robot, 2)
        self.robot.tuck_empty.assert_called_once()


if __name__ == "__main__":
    unittest.main()
