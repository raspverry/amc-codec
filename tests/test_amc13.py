import hashlib,sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc5,amc12,amc13 as af,amc13_latent as ad

class AMC13Tests(unittest.TestCase):
    def setUp(self):
        self.x=np.random.default_rng(13).integers(0,256,(31,39,4),dtype=np.uint8)
        self.base=amc5.encode(self.x,12,'wave_mix')
        self.rec=amc12.recode(self.base,mosaic=False)

    def test_model_fixed_and_embedded_distribution(self):
        for m,w in ((af,af.load_model()),(ad,ad.load())):
            b=m.wrap(self.rec,w,4);e=m.wrap(self.rec,w,4,embedded=True)
            y=m.decode(b);z=m.decode(e)
            np.testing.assert_array_equal(y,z)
            np.testing.assert_array_equal(y[...,3],self.x[...,3])
            self.assertEqual(len(b),len(self.rec)+m.HEAD.size)
            self.assertGreater(len(e),len(b))
            bad=w.copy();bad.flat[0]+=1
            with self.assertRaises(ValueError):m.decode(b,bad)
            broken=bytearray(e);broken[-1]^=1
            with self.assertRaises(ValueError):m.decode(bytes(broken))

    def test_old_and_new_entropy_same_out(self):
        for m,w in ((af,af.load_model()),(ad,ad.load())):
            for s in (2,4,6):
                np.testing.assert_array_equal(m.decode(m.wrap(self.base,w,s)),m.decode(m.wrap(self.rec,w,s)))

    def test_zero_model_exact_old_pixels(self):
        y=amc12.decode(self.rec)
        for m in (af,ad):
            w=np.zeros(m.SHAPE,np.int16)
            np.testing.assert_array_equal(m.decode(m.wrap(self.rec,w,4,embedded=True)),y)

    def test_af_integer_scalar_reference(self):
        y=amc12.decode(self.rec);q=12;w=af.load_model()
        f,g=af.features(af.components(y),q,0,len(y));p=af.predict_numerator(y,q,w)
        for i,j in [(0,0),(2,3),(30,38),(15,12)]:
            for k in range(3):
                s=sum(int(a)*int(b) for a,b in zip(f[i,j],w[g[i,j],:,k]))
                self.assertEqual(s,int(p[i,j,k]))
        z=af.correction(y,q,w,4)
        self.assertTrue(np.max(abs(z[...,:3].astype(int)-y[...,:3].astype(int)))<=2*q)

    def test_latent_flat_zero_and_odd_subsample(self):
        x=np.full((17,19,3),91,np.uint8);b=amc5.encode(x,11,'wave_mix_420')
        np.testing.assert_array_equal(ad.synthesis(b,ad.load(),6),amc12.decode(b))
        x=self.x[...,:3].copy();b=amc5.encode(x,13,'wave_adapt_420')
        y=ad.decode(ad.wrap(b,ad.load(),6,True));self.assertEqual(y.shape,x.shape)

    def test_centroid_identity(self):
        rng=np.random.default_rng(13);z=rng.normal(.23,.28,10000)
        mu=float(z.mean())
        self.assertAlmostEqual(float(np.mean(z*z)-np.mean((z-mu)**2)),mu*mu,places=13)

if __name__=='__main__':unittest.main()
