"""Endpoint regression cases for a single, released half-fold."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts.evaluate_shirt import score_shirt


class ShirtScoring(unittest.TestCase):
    def score(self, shape=None, pinned=1, slipped=False, arrived=True, released=True):
        flat = np.column_stack((-6.3 + .027*np.arange(13), np.full(13, 1.55), np.full(13, .654)))
        folded = flat.copy()
        if shape is None:
            shape = np.abs(np.arange(13) - 6)
        folded[:, 0] = -6.14 + .027*np.array(shape)
        folded[:6, 2] += .007
        raw, poses = [], []
        for i in range(23):
            at_bed = arrived and i > 0
            base = [-6.1, .8, 0.] if at_bed else [1.4, .4, 0.]
            pinch = pinned if 2 <= i <= 5 else None
            material = flat.copy() if i < 6 else folded.copy()
            hand = flat[1] + [0., 0., .02]
            if 2 <= i <= 5:
                motion = np.array([.085*(i-2), 0., .12 if i in (3, 4) else 0.])
                material[pinned] += motion
                if not slipped:
                    hand = material[pinned] + [0., 0., .02]
            if not released and i >= 6:
                pinch = pinned
            raw.append(dict(t=i*.1, strips=material.tolist(), pinch=pinch, hand=hand.tolist(),
                            jaw_m=.03 if pinch is not None else .09, bed_top=.65,
                            bed_bounds=[-7.06,-5.29,1.28,2.8]))
            poses.append(dict(t=i*.1, base=base))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, rows in [("shirt-physics", raw), ("evaluator", poses)]:
                (root / (name + ".jsonl")).write_text("\n".join(json.dumps(r) for r in rows))
            return score_shirt(root)

    def test_single_fold(self):
        self.assertTrue(self.score()["passed"])

    def test_accordion_passes_size_and_pair_tests_but_has_extra_creases(self):
        report = self.score([0,1,2,3,4,5,4,5,4,5,4,3,2])
        for check in ("ends_aligned", "folded_length", "layers_aligned"):
            self.assertTrue(report["checks"][check])
        self.assertFalse(report["checks"]["single_crease"])
        self.assertFalse(report["passed"])

    def test_contact_arrival_and_release(self):
        for case in ({"pinned": 7}, {"slipped": True}, {"arrived": False}, {"released": False}):
            with self.subTest(case=case):
                self.assertFalse(self.score(**case)["passed"])


if __name__ == "__main__":
    unittest.main()
