import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc14 as av,amc14_alloc as aq,amc14_pattern as ap,amc14_auto as auto,amc12_rd as ar

class AMC14Tests(unittest.TestCase):
    def test_model_digest(self):
        m=av.load_model()
        self.assertEqual(av.model_hash(m).hex(),'201b390b2f9092ebb7e77281621557732924c0570454a8c5332d3c34f7723588')
        for a,b in zip(m,av.from_raw(av.model_raw(m))):np.testing.assert_array_equal(a,b)
    def test_vector_packets_odd(self):
        v=np.random.default_rng(14).normal(0,18,(7,9,3))
        m=av.load_model()
        for o in (1,2,3):
            z,y,_,_=av.vq_band(v,8,1,o,m,.18)
            np.testing.assert_array_equal(y,av.read_band(z,7,9,o,m))
            zz=list(av.mixed_candidates(v,8,1,o,m,[.18]))
            self.assertEqual(len(zz),7)
            for z,y in zz:np.testing.assert_array_equal(y,av.read_band(z,7,9,o,m))
    def test_pattern_exact(self):
        rng=np.random.default_rng(51)
        for h,w in [(3,5),(8,8),(17,19)]:
            k=rng.integers(-15,16,(3,h,w),dtype=np.int32);k[rng.random(k.shape)<.8]=0
            parent=rng.integers(-5,6,k.shape,dtype=np.int32)
            for p in (None,parent):
                for o in (1,2,3):
                    b=ap.pack(k,o,p);np.testing.assert_array_equal(k,ap.unpack(b,k.shape,o,p))
    def test_steps_and_parent(self):
        rng=np.random.default_rng(18)
        k=rng.integers(-100,101,(3,5,7),dtype=np.int32)
        for s in (3,8,13,32):
            for r in range(len(ar.RATIOS)):
                q=np.rint(4*ar.quantstep(s,r)).astype(int);h=aq.step_header(q)
                np.testing.assert_array_equal(aq.read_header(h+b'\x01')[0],q)
                for u in (3,10,17,48):
                    for j in range(len(ar.RATIOS)):
                        t=np.rint(4*ar.quantstep(u,j)).astype(int)
                        np.testing.assert_array_equal(aq.parent((k,q),(9,11),t),ar.scaled_parent((k,s,r),(9,11),u,j))
        q=np.array([19,38,42]);h=aq.step_header(q);self.assertEqual(h[0],0)
        np.testing.assert_array_equal(aq.read_header(h+b'\x01')[0],q)
    def test_full_image(self):
        yy,xx=np.indices((31,39));x=np.stack([(xx*4+yy*2)%256,(xx*3+yy*3)%256,(xx*2+yy*4)%256,(xx*yy)%256],-1).astype(np.uint8)
        b=ar.encode(x,40);parent=ar.recode(b);m=av.load_model()
        z=av.refine(x,b,40,m,False);e=av.reframe(z,m,True)
        np.testing.assert_array_equal(av.decode(z,m),av.decode(e))
        with self.assertRaises(ValueError):av.decode(z,av.load_model(av.MODEL_PATH.with_name('amc14_fixed_model.json')))
        bad=bytearray(e);bad[-1]^=1
        with self.assertRaises(ValueError):av.decode(bytes(bad))
        p=ap.recode(parent);np.testing.assert_array_equal(ap.decode(p),ar.decode(parent))
        a=aq.refine(x,b,40);selected=auto.encode(x,40)
        self.assertLessEqual(len(selected),len(parent))
        for v in (z,e,p,a,selected):
            y=auto.decode(v);np.testing.assert_array_equal(y[...,3],x[...,3]);self.assertLessEqual(np.mean((x[...,:3].astype(float)-y[...,:3])**2),6.5025)
if __name__=='__main__':unittest.main()
