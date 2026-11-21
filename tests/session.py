"""Regression checks for successive instructions and isolated scoring windows."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from household.public_outcome import missing_transfer
from scripts.sequence import score_window
from scripts.session import run_turn


class SameWorldTurns(unittest.TestCase):
    def test_only_recent_public_dialogue_reaches_the_next_turn(self):
        history = [{"request": str(i), "report": "done", "state": "agent_reported_done"} for i in range(6)]
        state = {"report": "I saw the bottle.", "state": "agent_reported_done", "calls": ["internal trace"]}
        with patch("scripts.session.run_agent", return_value=("s", state)) as launch:
            run_turn(Path("data"), {"HOUSE_TEACHER_SOCKET":"teacher.sock"}, "Bring it back.", "auto", history)
        _, env, args = launch.call_args.args
        self.assertEqual(json.loads(env["HOUSE_PRIOR_TURNS"]), history[2:6])
        self.assertNotIn("--stepwise", args)
        self.assertNotIn("HOUSE_TEACHER_SOCKET", env)
        self.assertEqual(history[-1], {"request":"Bring it back.", "report":state["report"], "state":state["state"]})

    def test_a_transfer_claim_requires_a_release_in_the_current_turn(self):
        self.assertIsNotNone(missing_transfer("delivery", []))
        release = {"command": {"skill": "place", "label": "desk"},
                   "reply": {"ok": True, "result": {"released": "bottle", "target": "bedroom/desk"}}}
        self.assertIsNone(missing_transfer("delivery", [release]))
        self.assertIsNotNone(missing_transfer("all:delivery+cleanup", [release]))

    def test_turn_cannot_get_credit_from_previous_actions(self):
        with TemporaryDirectory() as folder:
            ep = Path(folder)
            path = ep / "agent.jsonl"
            path.write_text("earlier\n")
            offsets = {"agent.jsonl":path.stat().st_size}
            with path.open("a") as stream:
                stream.write("this turn\n")
            dest = ep / "turn-2"
            self.assertEqual(score_window(ep, ep, offsets, dest, "drawer"), {"drawer":False})
            self.assertEqual((dest / "agent.jsonl").read_text(), "this turn\n")
