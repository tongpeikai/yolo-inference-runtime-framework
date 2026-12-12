# SPDX-License-Identifier: Apache-2.0
import math, sys, unittest
sys.path.insert(0, 'python')
from yolo_bench import iou, postprocess
class ReferenceTests(unittest.TestCase):
    def test_nms_is_class_aware(self):
        rows=[[0,0,4,4,.9,.9,.1,.1],[.1,.1,4,4,.8,.8,.1,.1],[0,0,4,4,.8,.1,.1,.9]]
        out=postprocess(rows); self.assertEqual(len(out),2); self.assertEqual({x[5] for x in out},{0,2})
    def test_invalid_rows_are_ignored(self):
        self.assertEqual(postprocess([[0,0,-1,4,.9,.9,.1,.1],[math.nan,0,1,1,.9,.9,.1,.1]]),[])
    def test_iou(self): self.assertAlmostEqual(iou([0,0,2,2,1,0],[1,1,3,3,1,0]),1/7)
if __name__ == '__main__': unittest.main()
