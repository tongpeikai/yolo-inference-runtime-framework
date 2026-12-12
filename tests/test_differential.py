# SPDX-License-Identifier: Apache-2.0
"""Compare Python output with the C++ reference executable at box level."""
import os, subprocess, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1] / 'python'))
from yolo_bench import postprocess

def parse_dump(text):
    cases={}; current=None
    for line in text.splitlines():
        p=line.split('\t')
        if p[0]=='CASE': current=int(p[1]); cases[current]={'batch':int(p[2]),'boxes':int(p[3]),'classes':int(p[4]),'conf':float(p[5]),'iou':float(p[6]),'rows':[],'dets':[]}
        elif p[0]=='ROW': cases[int(p[1])]['rows'].append([float(x) for x in p[2:]])
        elif p[0]=='DET': cases[int(p[1])]['dets'].append([float(x) for x in p[2:6]]+[float(p[6]),int(p[7])])
    return cases

class DifferentialTests(unittest.TestCase):
    def test_cpp_python_outputs(self):
        binary=os.environ.get('YOLO_DIFFERENTIAL_BIN')
        if not binary: self.skipTest('set YOLO_DIFFERENTIAL_BIN to the built C++ dump executable')
        cases=parse_dump(subprocess.check_output([binary], text=True))
        for case in cases.values():
            expected=[]
            stride=5+case['classes']
            for b in range(case['batch']):
                rows=case['rows'][b*case['boxes']:(b+1)*case['boxes']]
                expected.extend(postprocess(rows, classes=case['classes'], conf=case['conf'], iou_threshold=case['iou']))
            actual=case['dets']; self.assertEqual(len(expected),len(actual))
            for py, cpp in zip(expected, actual):
                for a,b in zip(py[:5],cpp[:5]): self.assertAlmostEqual(a,b,delta=2e-5)
                self.assertEqual(int(py[5]),int(cpp[5]))

if __name__ == '__main__': unittest.main()
