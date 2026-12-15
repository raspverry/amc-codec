import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc9

class AMC9Tests(unittest.TestCase):
    def test_exact_integer_lifting_and_quantization(self):
        rng=np.random.default_rng(91)
        for h,w in [(1,1),(1,7),(8,1),(7,9),(36,21)]:
            x=rng.integers(0,256,(h,w,3),dtype=np.uint8)
            L,d=amc9.lift(x)
            np.testing.assert_array_equal(amc9.unlift(L,d,h,w),x)
            p=amc9.analytic(L)
            k=amc9.quantize(d,p,1)
            np.testing.assert_array_equal(amc9.restore(k,p,1),d)
            b=amc9.detail_packet(k,L,1)
            np.testing.assert_array_equal(amc9.read_detail(b,L,1),k)

    def test_real_haar_energy_identity(self):
        rng=np.random.default_rng(42)
        L,H,V,D=rng.normal(size=(4,3000))
        pixels=np.stack((L-H/2-V/2+D/4,L+H/2-V/2-D/4,
                         L-H/2+V/2-D/4,L+H/2+V/2+D/4))
        np.testing.assert_allclose(np.sum(pixels*pixels,axis=0),
                                   4*L*L+H*H+V*V+D*D/4,rtol=1e-13,atol=1e-13)

    def test_frozen_model(self):
        root=Path(__file__).resolve().parents[1]
        m=amc9.load_model(root/'benchmarks/public_reference/amc9_model_q10_2026-12-15.json')
        self.assertEqual(len(m),1188)
        r=amc9.load_model(root/'benchmarks/public_reference/amc9_rate_model_q10_2026-12-15.json')
        self.assertEqual(len(r),199)

    def test_fixed_point_inference(self):
        rng=np.random.default_rng(52)
        L=rng.integers(0,256,(12,13,3),dtype=np.uint8)
        model=[rng.integers(-300,301,s,dtype=np.int16) for s in amc9.SHAPES]
        b=amc9.serialize_model(model);m=amc9.deserialize_model(b)
        for a,c in zip(model,m):np.testing.assert_array_equal(a,c)
        p=amc9.predict(L,'learned',m)
        np.testing.assert_array_equal(p,amc9.predict(L,'learned',m))
        W,B,V,C=[a.astype(float)/amc9.SCALE for a in model]
        x=amc9.features(L).reshape(-1,24)/64
        # Q10 hidden rounding is part of bitstream convention.
        h=amc9.rdiv((amc9.features(L).reshape(-1,24).astype(np.int64)@m[0])+64*m[1],64)/amc9.SCALE
        z=64*(np.maximum(h,0)@V+C)
        e=np.clip(np.sign(z)*np.floor(np.abs(z)+.5),-128,128).reshape(p.shape)
        ref=np.clip(amc9.analytic(L)+e,-510,510).astype(np.int32)
        np.testing.assert_array_equal(ref,p)

    def test_model_embedded_crc_alpha(self):
        rng=np.random.default_rng(123);x=rng.integers(0,256,(19,23,4),dtype=np.uint8)
        weights=[rng.integers(-150,150,s,dtype=np.int16) for s in amc9.SHAPES]
        model=amc9.serialize_model(weights)
        for mode in amc9.MODES:
            b=amc9.encode(x,mode,3,3,model)
            y=amc9.decode(b)
            self.assertEqual(x.shape,y.shape)
            np.testing.assert_array_equal(x[...,3],y[...,3])
            self.assertEqual(amc9.HEAD.unpack_from(b)[8],len(model) if mode=='learned' else 0)
            self.assertRaises(ValueError,amc9.decode,b[:-1]+bytes([b[-1]^1]))

if __name__=='__main__':unittest.main()
