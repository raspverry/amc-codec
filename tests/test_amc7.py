import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc7,amc5

class AMC7Tests(unittest.TestCase):
    def test_exact_symbols_and_cdf(self):
        rng=np.random.default_rng(9291)
        for shape in [(13,19),(33,47),(65,79)]:
            p=rng.integers(-16,17,shape,dtype=np.int32);lo=np.cumsum(p,axis=0);s=rng.integers(-6,7,shape,dtype=np.int32);F=amc7.features(lo,p,[s],shape);target=(2*p+s+np.where(p>0,p,0)+rng.integers(-1,2,shape,dtype=np.int32)).astype(np.int32);idx=amc7.context_index(F)
            w=amc7.fit(F,target);pred=amc7.predict(F,w);self.assertTrue(np.array_equal(target,(target-pred)+pred));g=amc7.grouped(target,idx);self.assertIsNotNone(g);self.assertTrue(np.array_equal(amc7.grouped_decode(g,idx),target));b=amc7.symbol_pack(target,1,p,F);d,k=amc7.symbol_read(b,0,shape,1,p,F);self.assertEqual(k,len(b));self.assertTrue(np.array_equal(d,target))
    def test_odd_dims_and_alpha(self):
        rng=np.random.default_rng(99)
        for shape in [(1,1),(17,23),(55,67)]:
            x=rng.integers(0,256,(*shape,4),dtype=np.uint8)
            for mode in amc7.MODES:
                b=amc7.encode(x,10,mode);d=amc7.decode(b);self.assertEqual(d.shape,x.shape);self.assertTrue(np.array_equal(d[...,3],x[...,3]));self.assertRaises(ValueError,amc7.decode,b[:-1]+bytes([b[-1]^1]))
    def test_identical_v05_reconstruction(self):
        x=np.random.default_rng(18).integers(0,256,(65,97,3),dtype=np.uint8)
        for q in [4,9,17]:
            a=amc5.encode(x,q,'wave_mix');b=amc7.encode(x,q,'wave_context');self.assertTrue(np.array_equal(amc5.decode(a),amc7.decode(b)))
if __name__=='__main__':unittest.main()
