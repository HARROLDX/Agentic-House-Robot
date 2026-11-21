"""A retrieval may query custody, but evidence from another bottle must not authorize a new source."""
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from household.navigation import act, transform
from household.retrieval_request import clarification, retrieval_request
from household.robot import Robot
from scripts.agent_loop import drive, initial, ready_to_resume


class Poses:
    def __init__(self):
        self.at = {1:[-6., 0., 0.], 4:[1.4, .4, 0.], 5:[1.4, .35, 0.],
                   6:[1.2, .4, 0.], 7:[1.1, .3, 0.]}
    def base(self, stamp):
        return transform(self.at[stamp])


def observation(mapping, stamp, cloud, base):
    inverse = np.linalg.inv(mapping.base(stamp))
    return {"stamp":stamp, "base":act(inverse, base).tolist(), "points":act(inverse, cloud).tolist()}


class Relocation(unittest.TestCase):
    def setUp(self):
        robot = self.robot = Robot.__new__(Robot)
        robot.unfamiliar = False
        robot.map = Poses()
        x,y = np.meshgrid(np.linspace(1., 1.8, 12), np.linspace(0., .8, 12))
        patch = np.c_[x.ravel(), y.ravel(), np.full(x.size, .36)]
        item = np.c_[1.4 + (x.ravel()-1.4)*.1, .4 + (y.ravel()-.4)*.1, np.linspace(.365, .53, x.size)]
        self.target = observation(robot.map, 4, patch, [1.4, .4, .36])
        self.support = observation(robot.map, 6, patch, [1.4, .4, .36])
        self.item = observation(robot.map, 7, item, [1.4, .4, .45])
        self.transfer = {"subject":"bottle", "origin":{"stamp":1,"base":[.4, .1, .85]}, "pick_stamp":2,
                         "release":{"stamp":5,"base":[0., .05, .47]}, "target":self.target, "surface":"table"}
        robot.transfers = [self.transfer]
        robot.memory = {"bottle":self.item, "living/table":self.support}
        robot.held = None
        self.query = {"skill":"resolve_retrieval","room":"bedroom","subject":"bottle"}

    def test_recomputes_custody_and_relation_in_corrected_frames(self):
        verdict = self.robot.dispatch(self.query)
        self.assertEqual(verdict["last_confirmed"], {"room":"living","support":"table","stamp":7})
        self.assertEqual(verdict["selected"], "clarify")
        self.assertAlmostEqual(verdict["evidence"]["release_distance_m"], .02)
        self.assertEqual(verdict["evidence"]["on"]["state"], "consistent")
        self.robot.map.at[7][0] += .6
        self.assertEqual(self.robot.dispatch(self.query)["selected"], "inspect")

    def test_no_transfer_and_matching_destination_do_not_claim_conflict(self):
        self.assertEqual(self.robot.dispatch(dict(self.query,room="living"))["selected"], "untracked")
        self.robot.transfers = []
        self.assertEqual(self.robot.dispatch(self.query)["selected"], "untracked")

    def test_release_estimate_old_evidence_and_unobserved_targets_are_insufficient(self):
        original = deepcopy(self.robot.memory)
        for replacement in ({"stamp":7, "base":[0., 0., .36], "source":"release estimate"},
                            dict(self.item, stamp=5)):
            self.robot.memory["bottle"] = replacement
            self.assertEqual(self.robot.dispatch(self.query)["selected"], "inspect")
        self.robot.memory = original
        del self.robot.memory["living/table"]
        self.assertEqual(self.robot.dispatch(self.query)["selected"], "inspect")

    def test_rejected_support_latest_grasp_and_wrong_label_do_not_reuse_old_answer(self):
        target = self.transfer["target"]
        target["points"] = (np.array(target["points"]) + [0., 0., .19]).tolist()
        self.assertEqual(self.robot.dispatch(self.query)["selected"], "inspect")
        self.robot.transfers.append({"subject":"bottle","origin":self.transfer["origin"],"pick_stamp":9})
        self.assertEqual(self.robot.dispatch(self.query)["selected"], "inspect")
        self.robot.held = 'bottle'
        self.assertEqual(self.robot.dispatch(self.query)["selected"], "inspect")
        self.assertEqual(self.robot.dispatch(dict(self.query,subject="carton"))["selected"], "untracked")

    def test_older_source_does_not_silently_route_after_two_transfers(self):
        self.robot.map.at.update({10:[4.8, -.4, 0.], 11:[4.8, -.4, 0.]})
        second = dict(self.transfer, origin=self.transfer["release"], target=dict(self.target,stamp=10),
                      release={"stamp":11,"base":[.2, 0., .7]}, pick_stamp=8)
        self.robot.transfers.append(second)
        self.assertEqual(self.robot.dispatch(self.query)["selected"], "inspect")

    def test_held_reply_interruption_and_explicit_consent(self):
        with TemporaryDirectory() as directory:
            data = Path(directory)
            ep = data / "episode"
            ep.mkdir()
            (data / "active-run").write_text(str(ep))
            task = "去卧室拿之前那个瓶子。"
            state = initial(task, 12, ep, "runtime")

            def public(ep, cmd):
                if cmd["skill"] == "resolve_retrieval":
                    out = self.robot.dispatch(cmd)
                else:
                    out = {"status":{}, "navigate_room":{"arrived":True}, "dock":{"seen":True},
                           "pick":{"lifted":"bottle"}, "carry":{"carrying":"bottle"}}[cmd["skill"]]
                return {"ok":True,"result":out}

            self.robot.held = "bottle"
            drive(data, ep, state, lambda:None, None, None, 40, public)
            self.assertIn("夹爪", state["report"])
            with self.assertRaisesRegex(ValueError, "no confirmed alternate"):
                ready_to_resume(state, ep, "runtime", None, True)

            state = initial(task, 12, ep, "runtime")
            self.robot.held = None
            drive(data, ep, state, lambda:None, None, None, 40, public)
            with self.assertRaisesRegex(ValueError, "explicit user confirmation"):
                ready_to_resume(state, ep, "runtime", None)
            with self.assertRaisesRegex(ValueError, "motion contract"):
                ready_to_resume(dict(state, contract="inventory"), ep, "runtime", None, True)
            interrupted = deepcopy(state)
            interrupted["calls"][-1]["reply"] = None
            with self.assertRaisesRegex(RuntimeError, "dispatch interrupted"):
                ready_to_resume(interrupted, ep, "runtime", None, True)
            changed = deepcopy(state)
            self.assertTrue(ready_to_resume(changed, ep, "runtime", None, True))
            self.robot.map.at[7][0] += 1.
            drive(data, ep, changed, lambda:None, None, None, 40, public)
            self.assertEqual(changed["state"], "awaiting_confirmation")
            self.assertEqual([r["command"]["skill"] for r in changed["calls"]], ["status","resolve_retrieval","resolve_retrieval"])
            self.robot.map.at[7][0] -= 1.

            self.assertTrue(ready_to_resume(state, ep, "runtime", None, True))
            drive(data, ep, state, lambda:None, None, None, 40, public)
            self.assertEqual(state["state"], "public_postconditions_met")
            self.assertIn({"skill":"dock","label":"living/bottle"}, [r["command"] for r in state["calls"]])
            self.assertNotIn({"skill":"navigate_room","room":"bedroom"}, [r["command"] for r in state["calls"]])

    def test_new_rooms_are_bound_to_this_home_in_both_languages(self):
        rooms = {"study":[3,0], "workshop":[-2,4]}
        self.assertIsNone(retrieval_request("请去书房拿之前的瓶子。"))
        self.assertIsNone(retrieval_request("Fetch the bottle from the study and put it away.", rooms))
        zh = retrieval_request("请去书房拿之前的瓶子。", rooms)
        en = retrieval_request("Fetch the bottle from the study.", rooms)
        self.assertEqual(zh["room"], en["room"])
        self.assertEqual(zh["room"], "study")
        report = clarification(zh, {"last_confirmed":{"room":"workshop","support":"table"}})
        self.assertIn("从书房搬走", report)
        self.assertIn("workshop", report)

    def test_source_only_parser_and_no_motion_agent_handoff(self):
        for task in ("Move the kitchen bottle to the bedroom desk.", "把厨房瓶子搬到卧室。",
                     "到客厅后告诉我瓶子是否在卧室桌上", "去卧室拿之前那个瓶子，然后扔掉。"):
            self.assertIsNone(retrieval_request(task))
        for task, expected in (("去卧室拿之前那个瓶子。", "需要我去客厅取吗？"),
                               ("Fetch the bottle from the bedroom.", "Should I fetch it there?")):
            with TemporaryDirectory() as directory:
                data = Path(directory)
                ep = data / "episode"
                ep.mkdir()
                (data / "active-run").write_text(str(ep))
                state = initial(task, 3, ep, "runtime")
                def public(ep, command):
                    if command == {"skill":"status"}:
                        return {"ok":True, "result":{}}
                    self.assertEqual(command, self.query)
                    return {"ok":True, "result":self.robot.dispatch(command)}
                drive(data, ep, state, lambda:None, None, None, 40, public,
                      planner_factory=lambda:self.fail("planner reached before clarification"))
                self.assertEqual(state["state"], "awaiting_confirmation")
                self.assertIn(expected, state["report"])
                self.assertEqual([row["command"]["skill"] for row in state["calls"]], ["status","resolve_retrieval"])


if __name__ == "__main__":
    unittest.main()
