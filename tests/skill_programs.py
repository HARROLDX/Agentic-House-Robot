"""Regression checks for generated-code restrictions and validation-only registration."""
import tempfile
import unittest
from pathlib import Path
from household.skill_programs import compile_program, fingerprint, run_program
from household.skill_store import SkillStore

QUERY = {"skill": "relation", "subject": "bottle", "reference": "bedroom/desk", "predicate": "on"}
PROGRAM = {"name": "guide_if_present", "description": "Guide the user to a bottle on the desk.",
           "steps": [QUERY, {"when": "consistent", "then": [{"skill": "dock", "label": "bedroom/desk"}]}]}


class GeneratedSkillTest(unittest.TestCase):
    def test_conditional_call_matches_sensor_reply(self):
        for state, expected in (("consistent", ["relation", "dock"]), ("contradicted", ["relation"]), ("unknown", ["relation"])):
            def call(step):
                return {"ok": True, "result": {"state": state} if step == QUERY else {"seen": True}}
            result = run_program(PROGRAM, call)
            self.assertEqual([r["command"]["skill"] for r in result["trace"]], expected)
        self.assertFalse(run_program(PROGRAM, lambda cmd: {"ok": False})["ok"])

    def test_reject_untrusted_programs(self):
        for step in ({"skill": "exec", "code": "print(1)"}, {"skill": "navigate_xy", "xy": [0, 0]},
                     {"skill": "inspect", "label": "../secret"}, {"skill": "look", "tilt_deg": float("inf")},
                     {"when": "unknown", "then": [{"skill": "carry"}]}, {"skill": "status", "extra": 1}):
            with self.subTest(step=step), self.assertRaises(ValueError):
                compile_program({**PROGRAM, "steps": [step]})
        with self.assertRaises(ValueError):
            compile_program({**PROGRAM, "steps": [{"skill": "status"}]*25})
        with self.assertRaises(ValueError):
            compile_program({**PROGRAM, "name": "pick"})

    def test_failed_partial_or_duplicate_trials_cannot_register(self):
        with tempfile.TemporaryDirectory() as d:
            store = SkillStore(Path(d))
            item = dict(program_sha256=fingerprint(PROGRAM), runtime_sha256="runtimeA", contract="guide",
                        scenario="desk", episode="first", passed=True)
            other = dict(item, scenario="floor", episode="second")
            for receipts in ([item], [item, dict(other, passed=False)], [item, dict(other, episode="first")]):
                with self.assertRaises(ValueError):
                    store.register_validated(PROGRAM, "runtimeA", "guide", receipts, ["desk","floor"])
            self.assertEqual(store.catalog("runtimeA"), [])
            for _ in range(2):
                store.register_validated(PROGRAM, "runtimeA", "guide", [item, other], ["desk","floor"])
            self.assertEqual(len(store.catalog("runtimeA")), 1)
            self.assertEqual(store.resolve(PROGRAM["name"], "runtimeA"), PROGRAM)
            with self.assertRaises(ValueError):
                store.resolve(PROGRAM["name"], "new runtime")


if __name__ == "__main__":
    unittest.main()
