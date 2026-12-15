import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc5,amc6

class CodecTests(unittest.TestCase):
    def test_round_trip_and_alpha(self):
        rng=np.random.default_rng(7001)
        for h,w in [(1,1),(19,37),(48,64),(65,97)]:
            x=rng.integers(0,256,(h,w,4),dtype=np.uint8)
            for m in amc6.MODES:
                with self.subTest(shape=x.shape,mode=m):
                    z=amc6.encode(x,9,m);d=amc6.decode(z)
                    self.assertEqual(d.shape,x.shape)
                    self.assertTrue(np.array_equal(d[...,3],x[...,3]))
                    with self.assertRaises(ValueError):amc6.decode(z[:-1]+bytes([z[-1]^1]))
    def test_v05_compatibility(self):
        x=np.random.default_rng(91).integers(0,256,(33,45,3),dtype=np.uint8)
        for m in ['wave_mix','bandklt_rd','poly_palette_cat','dct_mix8']:
            z=amc5.encode(x,10,m);self.assertTrue(np.array_equal(amc5.decode(z),amc6.decode(z)))
    def test_tree_encoder_reconstruction(self):
        rng=np.random.default_rng(219)
        for root in [16,32,64]:
            x=rng.normal(0,40,(49,67));z,r=amc6.tree_encode(x,10,0,root,0);y,p=amc6.tree_decode(z,0,*x.shape,10,0,root,0)
            self.assertEqual(p,len(z));self.assertTrue(np.array_equal(r,y))

if __name__=='__main__':unittest.main()
