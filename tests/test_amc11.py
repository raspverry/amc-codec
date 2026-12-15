import importlib.util,os,platform,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'codec'),str(ROOT/'benchmarks')]
import amc11,amc11_core as c,amc10,rans
from autodiff11 import T,ADOps

class AMC11Tests(unittest.TestCase):
    def test_lifting_inverse(self):
        rng=np.random.default_rng(303)
        for lev in (1,2,3,4):
            p=c.init(lev,8,303);x=amc11.padded(rng.integers(0,256,(31,35,3),dtype=np.uint8),lev)
            L,D=c.analysis(x,p,lev,c.NumpyOps)
            np.testing.assert_allclose(c.synthesis(L,D,p,c.NumpyOps),x,rtol=0,atol=2e-15)

    def test_file_and_profile(self):
        rng=np.random.default_rng(22)
        x=rng.integers(0,256,(31,35,4),dtype=np.uint8)
        model=amc11.model_packet(c.init(3,8),3,8)
        b=amc11.encode(x,6,model);y=amc11.decode(b)
        self.assertEqual(y.shape,x.shape)
        np.testing.assert_array_equal(y[...,3],x[...,3])
        sh=amc11.to_shared(b,model)
        self.assertEqual(sh,amc11.encode(x,6,model,shared=True))
        self.assertEqual(len(sh),len(b)-len(model)+32)
        np.testing.assert_array_equal(y,amc11.decode(sh,model))
        with self.assertRaises(ValueError):amc11.decode(sh)
        with self.assertRaises(ValueError):amc11.decode(sh,model+b'!')
        with self.assertRaises(ValueError):amc11.decode(b[:-1]+bytes([b[-1]^1]))

    def test_indexed_native_and_python(self):
        rng=np.random.default_rng(420)
        freq=amc10.frequencies(rng.integers(400,30000,18,dtype=np.int16))
        ids=rng.integers(0,amc10.ESC+1,1200,dtype=np.uint32)
        sched=rng.integers(0,18,1200,dtype=np.uint32)
        b=rans.enc_indexed(ids,sched,freq);np.testing.assert_array_equal(rans.dec_indexed(b,sched,freq),ids)
        lib=rans.lib
        try:
            rans.lib=None
            p=rans.enc_indexed(ids,sched,freq)
            self.assertEqual(p,b)
            np.testing.assert_array_equal(rans.dec_indexed(b,sched,freq),ids)
        finally:rans.lib=lib

    def test_conditional_entropy_packet(self):
        import amc3,amc8
        rng=np.random.default_rng(93)
        prev=rng.integers(-20,21,(1,4,5,9))
        ctx=c.context_index(prev,False)[0]
        self.assertEqual(ctx.shape,(8,10))
        k=rng.integers(-220,221,(8,10,9),dtype=np.int32)
        ratios=np.full((8,9),24000,dtype='<i2')
        u=amc10.zig(k).ravel();esc=u>=amc10.ESC
        payload=rans.enc_indexed(np.minimum(u,amc10.ESC).astype(np.uint32),amc11.schedule(ctx,9),amc10.frequencies(ratios.ravel()))
        b=b'\x03'+ratios.tobytes()+amc3._len(payload)+amc8.pack_z(k.ravel()[esc].astype('<i2'))
        np.testing.assert_array_equal(amc11.entropy_read(b,k.shape,ctx),k)
        with self.assertRaises(ValueError):amc11.entropy_read(b,k.shape)

    def test_full_objective_gradient(self):
        rng=np.random.default_rng(913);levels=2
        p={k:v.astype(np.float64) for k,v in c.init(levels,4).items()}
        x=rng.uniform(-.8,.8,(1,8,8,3));L,D=c.analysis(x,p,levels,c.NumpyOps)
        noise=[rng.uniform(-.4,.4,v.shape) for v in D+[L]]
        pp={k:T(v.copy()) for k,v in p.items()}
        loss,_,_=c.objective(T(x),pp,levels,6,ADOps,noise);loss.backward()
        for k in ('0.update.w1','0.predict.b2','1.step','coarse.prior','1.gain'):
            idx=np.unravel_index(np.argmax(np.abs(pp[k].grad)),pp[k].grad.shape)
            old=p[k][idx];eps=1e-6
            p[k][idx]=old+eps;a=c.objective(x,p,levels,6,c.NumpyOps,noise)[0]
            p[k][idx]=old-eps;b=c.objective(x,p,levels,6,c.NumpyOps,noise)[0]
            p[k][idx]=old
            self.assertAlmostEqual(float(pp[k].grad[idx]),float((a-b)/(2*eps)),delta=1e-7,msg=k)

    @unittest.skipUnless(platform.system()=='Darwin' and importlib.util.find_spec('mlx') is not None,'Apple Silicon MLX runtime unavailable')
    def test_mlx_training_step(self):
        import mlx.core as mx
        import mlx.optimizers as optim
        if os.environ.get('AMC11_MLX_CPU')=='1':mx.set_default_device(mx.cpu)
        p=c.init(2,4);x=np.random.default_rng(95).uniform(-.8,.8,(1,8,8,3)).astype(np.float32)
        pp={k:mx.array(v) for k,v in p.items()};ops=c.MLXOps(mx)
        def f(p,x):return c.objective(x,p,2,6,ops)
        result,g=mx.value_and_grad(f)(pp,mx.array(x));mx.eval(result,g)
        expected=c.objective(x,p,2,6,c.NumpyOps)
        np.testing.assert_allclose([float(a.item()) for a in result],expected,rtol=5e-4,atol=1e-6)
        opt=optim.Adam(learning_rate=.001,bias_correction=True)
        nxt=opt.apply_gradients(g,pp);mx.eval(nxt,opt.state)
        self.assertTrue(all(np.isfinite(np.array(a)).all() for a in nxt.values()))

if __name__=='__main__':unittest.main()
