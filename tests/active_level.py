"""Cover the frozen stopping rule, missing evidence, and right-label/wrong-object case."""
import unittest

import numpy as np
from tools.analysis.active_level_analysis import first_valid, grade, record


class Frames:
    def base(self, t):
        return np.eye(4)


class EqualHeightTest(unittest.TestCase):
    def setUp(self):
        self.desk=dict(stamp=1.,base=[0,0,.75],points=[[x,y,.75] for x in (-1,0,1) for y in (-1,0,1)])
        self.physical=[dict(t=1.,bottle=[2.,0,.84])]
        self.missing=dict(slot=0,visibility="absent",methods={"qwen":{"record":None}})
        self.wrong=dict(slot=1,visibility="absent",methods={"qwen":{"record":dict(
            stamp=1.,base=[3,0,.84],points=[[3,0,.75]]*20)}})
        self.right=dict(slot=2,visibility="visible",methods={"qwen":{"record":dict(
            stamp=1.,base=[2.,0,.84],points=[[2.,0,.75]]*20)}})

    def test_earliest_usable_proposal_even_if_later_target_is_correct(self):
        vs=[self.missing,self.wrong,self.right]
        self.assertIs(first_valid(vs,"qwen"),self.wrong)
        r=grade(Frames(),self.desk,self.physical,False,vs,"qwen",True)
        self.assertEqual(r["relation"],"contradicted")
        self.assertFalse(r["joint"])
        q=grade(Frames(),self.desk,self.physical,False,[self.right],"qwen",False)
        self.assertTrue(q["joint"])
        self.assertFalse(q["joint_with_reference"])

    def test_inspection_cannot_receive_completion_credit(self):
        r=grade(Frames(),self.desk,self.physical,False,[None,self.missing],"qwen",True)
        self.assertIsNone(r["selected"])
        self.assertFalse(r["joint"])

    def test_memory_sampling_matches_the_original_controller(self):
        self.assertIsNone(record(np.ones((60,3)),1.))
        self.assertEqual(len(record(np.ones((64,3)),1.)["points"]),16)


if __name__=="__main__":
    unittest.main()
