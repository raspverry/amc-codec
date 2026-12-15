import ctypes as C
import unittest,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'codec'))
import ctx12,amc5,amc10,amc11,amc12

class AMC12Tests(unittest.TestCase):
    def test_integer_posterior_against_independent_reference(self):
        fn=ctx12.lib.ctx12_reweight;fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int];fn.restype=C.c_int
        rng=np.random.default_rng(12);w=np.array([686,682,682,682,682,682],np.uint16)
        for _ in range(1500):
            p=rng.integers(1,4096,6,dtype=np.uint16);bit=int(rng.integers(0,2))
            old=list(map(int,w));likelihood=[int(q) if bit else 4096-int(q) for q in p]
            products=[a*b for a,b in zip(old,likelihood)];den=sum(products)
            expected=[4032*v//den+10 for v in products];expected[0]+=4096-sum(expected)
            self.assertEqual(fn(p.ctypes.data,w.ctypes.data,bit),0)
            self.assertEqual(list(w),expected);self.assertEqual(int(w.sum()),4096);self.assertGreaterEqual(int(w.min()),10)
            mix=(sum(int(a)*int(b) for a,b in zip(w,p))+2048)//4096
            self.assertTrue(1<=mix<=4095)

    def test_all_native_modes_and_contexts(self):
        rng=np.random.default_rng(912)
        v=rng.integers(-77,78,(4,35,39),dtype=np.int32)
        v[1]=2*v[0]+rng.integers(-2,3,v[0].shape);v[2]=0;v[3,:17,:19]=0
        par=rng.integers(-6,7,v.shape,dtype=np.int32)
        for parent in (None,par):
            for m in range(5):
                b=ctx12.encode(v,[0,1,2,3],parent,m)
                np.testing.assert_array_equal(ctx12.decode(b,v.shape,[0,1,2,3],parent),v)
                self.assertEqual(b,ctx12.encode(v,[0,1,2,3],parent,m))

    def test_mosaic_odd_shape_and_constant_tile(self):
        rng=np.random.default_rng(44);x=np.zeros((3,139,151),np.int32)
        x[:,:64,:64]=np.array([8,-5,0])[:,None,None]
        x[:,64:,:64]=rng.integers(-12,12,(3,75,64));x[:,:64,64:]=np.arange(87)[None,None,:]
        parent=rng.integers(0,10,x.shape,dtype=np.int32)
        for t in (64,128):
            b=ctx12.mosaic_encode(x,[0,1,2],parent,t)
            np.testing.assert_array_equal(ctx12.decode(b,x.shape,[0,1,2],parent),x)
            with self.assertRaises(ValueError):ctx12.decode(b+b'x',x.shape,[0,1,2],parent)
        b=ctx12.mosaic_encode(x,[0,1,2],None,64)
        self.assertLess(len(b),min(len(ctx12.encode(x,[0,1,2],None,m)) for m in range(5)))

    def test_image_recode_all_formats(self):
        rng=np.random.default_rng(52);yy,xx=np.mgrid[:57,:61]
        x=np.stack(((xx*4+yy*2)%256,(xx*3)%256,(yy*5)%256,rng.integers(0,256,xx.shape)),axis=-1).astype(np.uint8)
        mb10=amc10.load_model(ROOT/'benchmarks/public_reference/amc10_identity_model_2026-12-15.json')
        mb11=amc11.load_model(ROOT/'benchmarks/public_reference/amc11_learned_model_2026-12-15.json')
        cases=[(amc5.encode(x,8,m,1),None) for m in amc12.WAVE_MODES]
        cases.extend([(amc10.encode(x,8,'scalar'),None),(amc10.encode(x,8,'hybrid',mb10,calibrate=True,adapt_steps=True),None),
                      (amc11.encode(x,8,mb11),None),(amc11.encode(x,8,mb11,shared=True),mb11)])
        for b,model in cases:
            a=amc12.decode(b,model)
            self.assertTrue(np.array_equal(a[...,3],x[...,3]))
            p=amc12.recode(b,model,mosaic=False);z=amc12.recode(p,model,mosaic=True)
            self.assertLessEqual(len(p),len(b));self.assertLessEqual(len(z),len(p))
            np.testing.assert_array_equal(amc12.decode(z,model),a)
            with self.assertRaises(ValueError):amc12.decode(z[:-1]+bytes((z[-1]^1,)),model)
        b=amc11.encode(x,8,mb11,shared=True)
        new=amc12.walk11(b,mb11,rec=True,stats={})
        with self.assertRaises(ValueError):amc12.decode(new)

    def test_ar12_pixel_domain_allocation_and_alpha(self):
        import amc12_rd,amc4,amc3
        rng=np.random.default_rng(71)
        xx,yy=np.meshgrid(np.arange(31),np.arange(33))
        rgb=np.stack((50+3*xx,110+2*yy,20+xx+3*yy),-1).astype(np.uint8)
        x=np.concatenate((rgb,rng.integers(0,256,(33,31,1),dtype=np.uint8)),axis=-1)
        trace={};b=amc12_rd.encode(x,40.,trace);y=amc12.decode(b)
        mse=float(np.mean((rgb.astype(float)-y[...,:3])**2))
        self.assertLessEqual(mse,6.5025);self.assertAlmostEqual(mse,trace['decoded_mse'],places=12)
        self.assertLessEqual(trace['optimized_tree_bytes'],trace['initial_tree_bytes'])
        self.assertLessEqual(trace['post_entropy_tree'],trace['pre_entropy_tree'])
        np.testing.assert_array_equal(y[...,3],x[...,3])
        z=amc12_rd.recode(b);self.assertLessEqual(len(z),len(b));np.testing.assert_array_equal(amc12.decode(z),y)
        np.testing.assert_allclose(amc3.C.T@amc3.C,np.eye(3),atol=1e-12)
        # Independent inverse transform verifies cross-band additivity and
        # the quadratic replacement identity for the linear synthesis.
        a=np.zeros((15,17,3));b0=a.copy();a[:4,:5]=rng.normal(size=(4,5,3));b0[:4,5:9]=rng.normal(size=(4,4,3))
        ea=amc12_rd.raw_synth(a);eb=amc12_rd.raw_synth(b0)
        combined=amc12_rd.raw_synth(a+b0)
        np.testing.assert_allclose(combined,ea+eb,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(np.sum(combined**2),np.sum(ea**2)+np.sum(eb**2)+2*np.sum(ea*eb),rtol=1e-12)

    def test_new_magic_for_all_variants(self):
        x=np.zeros((13,17,3),np.uint8);x[3:7,8:10]=180
        mb=amc11.load_model(ROOT/'benchmarks/public_reference/amc11_fixed_model_2026-12-15.json')
        for b,fn,magic in [(amc5.encode(x,8,'wave_mix'),amc12.walk_wave,b'AW12'),(amc10.encode(x,8,'scalar'),amc12.walk10,b'AM12'),(amc11.encode(x,8,mb),amc12.walk11,b'AL12')]:
            z=fn(b,rec=True,stats={})
            self.assertEqual(z[:4],magic);np.testing.assert_array_equal(amc12.decode(b),amc12.decode(z))

if __name__=='__main__':unittest.main()
