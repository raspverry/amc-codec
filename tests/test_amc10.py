import unittest,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'codec'),str(ROOT/'benchmarks')]
import amc10,rans
from train10 import laplace,objective

class AMC10Tests(unittest.TestCase):
    def model(self):
        return amc10.model_packet(np.eye(12),np.full(12,np.log(6)),np.zeros(12),np.zeros(12))

    def test_frozen_models(self):
        for name,n in [('identity',95),('learned',362)]:
            b=amc10.load_model(ROOT/'benchmarks'/'public_reference'/f'amc10_{name}_model_2026-12-15.json')
            self.assertEqual(len(b),n)

    def test_integer_cdf_and_interleaved_rans(self):
        rng=np.random.default_rng(10)
        f=amc10.frequencies(np.array([0,1024,15555,31000,32767],np.int16))
        self.assertTrue(np.all(f.sum(1)==4096));self.assertTrue(np.all(f>0))
        ids=rng.integers(0,amc10.ALPHABET,(147,5),dtype=np.uint32)
        b=rans.enc_interleaved(ids,f)
        np.testing.assert_array_equal(rans.dec_interleaved(b,ids.size,f),ids.ravel())
        lib=rans.lib
        try:
            rans.lib=None
            self.assertEqual(rans.enc_interleaved(ids,f),b)
            np.testing.assert_array_equal(rans.dec_interleaved(b,ids.size,f),ids.ravel())
        finally:rans.lib=lib

    def test_laplace_and_training_gradients(self):
        rng=np.random.default_rng(84);u=rng.uniform(-4,4,(8,12));b=rng.uniform(.2,3,12);eps=1e-6
        v,g,h=laplace(u,b)
        np.testing.assert_allclose(g,(laplace(u+eps,b)[0]-laplace(u-eps,b)[0])/(2*eps),rtol=2e-5,atol=1e-7)
        np.testing.assert_allclose(h,(laplace(u,b*np.exp(eps))[0]-laplace(u,b*np.exp(-eps))[0])/(2*eps),rtol=2e-5,atol=1e-7)
        X=rng.normal(size=(13,12));params=[np.eye(12),np.log(np.full(12,5.)),rng.normal(0,.1,12),rng.normal(0,.2,12)]
        n=rng.uniform(-.5,.5,X.shape);v,grads=objective(X,*params,n)
        for j,p in enumerate(params):
            k=(3,7) if j==0 else (3,)
            p[k]+=eps;v1=objective(X,*params,n)[0];p[k]-=2*eps;v2=objective(X,*params,n)[0];p[k]+=eps
            self.assertAlmostEqual(grads[j][k],(v1-v2)/(2*eps),places=6)

    def test_vectors_and_escapes(self):
        rng=np.random.default_rng(55);x=rng.normal(size=(7,9,3))
        np.testing.assert_array_equal(amc10.unvectors(amc10.vectors(x),7,9),x)
        m=amc10.read_model(self.model());k=rng.integers(-70,71,(8,11,12),dtype=np.int32)
        for scale in (-2,-1,0,1,2):
            np.testing.assert_array_equal(amc10.static_unpack(amc10.static_pack(k,m,scale),k.shape,m,scale),k)
        x=rng.integers(0,256,(33,41,3),dtype=np.uint8);mb=self.model()
        a=amc10.encode(x,8,'identity',mb);b=amc10.encode(x,8,'identity',mb,calibrate=True)
        self.assertLessEqual(len(b),len(a));np.testing.assert_array_equal(amc10.decode(a),amc10.decode(b))
        r=amc10.recalibrate(a);self.assertLessEqual(len(amc10.recalibrate(r)),len(r));self.assertLessEqual(len(r),len(a));np.testing.assert_array_equal(amc10.decode(a),amc10.decode(r))

    def test_image_roundtrip_and_crc(self):
        rng=np.random.default_rng(29);mb=self.model()
        for h,w in [(1,1),(1,9),(5,7),(29,31)]:
            x=rng.integers(0,256,(h,w,4),dtype=np.uint8)
            for mode in amc10.MODES:
                b=amc10.encode(x,7,mode,mb);y=amc10.decode(b)
                self.assertEqual(y.shape,x.shape);np.testing.assert_array_equal(y[...,3],x[...,3])
                self.assertEqual(b,amc10.encode(x,7,mode,mb))
                self.assertRaises(ValueError,amc10.decode,b[:-1]+bytes([b[-1]^1]))
            b=amc10.encode(x,7,'hybrid',mb,calibrate=True,adapt_steps=True);self.assertEqual(amc10.decode(b).shape,x.shape)

if __name__=='__main__':unittest.main()
