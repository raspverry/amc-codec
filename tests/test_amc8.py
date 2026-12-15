import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc8


class AMC8Tests(unittest.TestCase):
    def test_pareto_against_brute_force(self):
        rng=np.random.default_rng(83)
        a=[amc8.Point(int(rng.integers(1,100)),bytes(int(rng.integers(1,30)))) for _ in range(12)]
        b=[amc8.Point(int(rng.integers(1,100)),bytes(int(rng.integers(1,30)))) for _ in range(12)]
        combinations=[amc8.Point(p.sse+q.sse,b'X'+p.body+q.body,2) for p in a for q in b]
        front=amc8.pareto(combinations,None)
        for budget in range(0,201):
            all_sizes=[p.size for p in combinations if p.sse<=budget]
            frontier_sizes=[p.size for p in front if p.sse<=budget]
            self.assertEqual(min(all_sizes,default=math.inf),min(frontier_sizes,default=math.inf))

    def test_surface_and_split(self):
        x=np.zeros((35,51,3),np.uint8)
        x[:,:25]=[30,40,50]
        x[:,25:]=[190,180,170]
        root,front=amc8.search(x,depth=1,min_side=8,modes=(),cap=None)
        p=amc8.select(front,60,x.size)
        self.assertEqual(p.leaves,2)
        self.assertEqual(p.size,9)
        self.assertLess(p.size,amc8.select(root,60,x.size).size)
        blob=amc8.wrap(x,p)
        np.testing.assert_array_equal(amc8.decode(blob),x)
        self.assertEqual(len(blob),amc8.HEADER.size+p.size)

    def test_alpha_lossless_crc_and_actual_sse(self):
        rng=np.random.default_rng(42)
        for h,w in [(1,1),(15,17),(31,47)]:
            x=rng.integers(0,256,(h,w,4),dtype=np.uint8)
            root,front=amc8.search(x[...,:3],depth=2,min_side=6,modes=(),cap=None)
            for target in (35.,40.,45.,60.):
                p=amc8.select(front,target,h*w*3)
                b=amc8.wrap(x,p)
                y=amc8.decode(b)
                self.assertEqual(amc8.sse(x[...,:3],y[...,:3]),p.sse)
                self.assertGreaterEqual(amc8.psnr(p.sse,h*w*3),target)
                np.testing.assert_array_equal(x[...,3],y[...,3])
                with self.assertRaises(ValueError):
                    amc8.decode(b[:-1]+bytes([b[-1]^1]))

    def test_legacy_tile_roundtrip(self):
        y,x=np.mgrid[:23,:37]
        rgb=np.stack((2*x+10,3*y+40,(x+y)*2+20),-1).astype(np.uint8)
        leaf=amc8.amc5.encode(rgb,4,'wave_mix')
        p=amc8.Point(amc8.sse(rgb,amc8.amc5.decode(leaf)),amc8.frame(amc8.LEGACY,leaf))
        np.testing.assert_array_equal(amc8.decode(amc8.wrap(rgb,p)),amc8.amc5.decode(leaf))


if __name__=='__main__':
    unittest.main()
