"""Backend-independent differentiable multiscale neural lifting graph.

Training uses a rounded forward pass with a straight-through quantizer (or
deterministic additive noise for gradient checks). CPU and MLX share this graph.
"""
import math
import numpy as np


def shapes(levels,width):
    if not 1<=levels<=4 or not 4<=width<=128:raise ValueError('network dimensions')
    s={}
    for i in range(levels):
        for name,ni,no in (('update',9,3),('predict',15,9)):
            p=f'{i}.{name}.'
            s.update({p+'w1':(ni,width),p+'b1':(width,),p+'w2':(width,no),p+'b2':(no,)})
        s[f'{i}.step']=(9,);s[f'{i}.prior']=(9,);s[f'{i}.gain']=(9,)
    s['coarse.step']=(3,);s['coarse.prior']=(3,)
    return s


def init(levels=3,width=16,seed=1101,fixed=False):
    rng=np.random.default_rng(seed);out={}
    for k,s in shapes(levels,width).items():
        if k.endswith('.step'):v=np.full(s,math.log(.6 if k!='coarse.step' else .8))
        elif k.endswith('.prior'):v=np.full(s,math.log(.045 if k!='coarse.prior' else .30))
        elif k.endswith('.gain'):v=np.full(s,.15)
        elif fixed or k.endswith('b1') or k.endswith('b2'):v=np.zeros(s)
        elif k.endswith('w1'):v=rng.normal(0,.14,s)
        else:v=rng.normal(0,.008,s)
        out[k]=v.astype(np.float32)
    return out


def haar(x,ops):
    a,b,c,d=x[:,::2,::2],x[:,::2,1::2],x[:,1::2,::2],x[:,1::2,1::2]
    return (a+b+c+d)*.25,ops.cat(((b+d-a-c)*.25,(c+d-a-b)*.25,(a+d-b-c)*.25),-1)


def unhaar(L,D,ops):
    H,V,T=D[...,:3],D[...,3:6],D[...,6:]
    a,b,c,d=L-H-V+T,L+H-V-T,L-H+V-T,L+H+V+T
    B,h,w,_=L.shape
    top=ops.reshape(ops.cat((a,b),-1),(B,h,2*w,3))
    bot=ops.reshape(ops.cat((c,d),-1),(B,h,2*w,3))
    return ops.reshape(ops.stack((top,bot),2),(B,2*h,2*w,3))


def features(L,ops):
    left=ops.cat((L[:,:,:1],L[:,:,:-1]),2)
    right=ops.cat((L[:,:,1:],L[:,:,-1:]),2)
    up=ops.cat((L[:,:1],L[:,:-1]),1)
    down=ops.cat((L[:,1:],L[:,-1:]),1)
    return ops.cat((L,left-L,right-L,up-L,down-L),-1)


def net(x,p,key,ops,scale):
    s=x.shape;v=ops.reshape(x,(-1,s[-1]))
    h=ops.tanh(v@p[key+'w1']+p[key+'b1'])
    y=ops.tanh(h@p[key+'w2']+p[key+'b2'])*scale
    return ops.reshape(y,(*s[:-1],p[key+'b2'].shape[0]))


def analysis(x,p,levels,ops):
    ds=[]
    for i in range(levels):
        L,D=haar(x,ops)
        L=L+net(D,p,f'{i}.update.',ops,.25)
        D=D-net(features(L,ops),p,f'{i}.predict.',ops,.5)
        ds.append(D);x=L
    return x,ds


def synthesis(L,details,p,ops):
    for i in reversed(range(len(details))):
        D=details[i]+net(features(L,ops),p,f'{i}.predict.',ops,.5)
        L=L-net(D,p,f'{i}.update.',ops,.25)
        L=unhaar(L,D,ops)
    return L


CONTEXT_THRESHOLDS=(.5,1.,2.,4.,8.,16.,32.)
CONTEXT_LOG=np.log1p(np.array([.25,.75,1.5,3.,6.,12.,24.,48.],np.float64))


def context_index(k,coarse):
    # k is B,H,W,C, integer quantized decoded symbols. No floating synthesis
    # enters the entropy schedule. Coarse LL uses edge-clamped differences.
    k=np.rint(k).astype(np.int64)
    if coarse:
        dx=np.diff(k,axis=2,prepend=k[:,:,:1]);dy=np.diff(k,axis=1,prepend=k[:,:1])
        activity=np.sum(np.abs(dx)+np.abs(dy),axis=-1)/k.shape[-1]
    else:
        activity=np.sum(np.abs(k),axis=-1)/k.shape[-1]
        activity=np.repeat(np.repeat(activity,2,axis=1),2,axis=2)
    return np.searchsorted(CONTEXT_THRESHOLDS,activity,side='right').astype(np.uint8)


def objective(x,p,levels,q,ops,noise=None,lambda_scale=1.5):
    """Pixel-domain RD objective: all scales, neural parameters and prior trained jointly.
    x is normalized RGB; rate is BITS per input pixel. Noise mode is differentiable;
    default hard rounding uses the straight-through gradient estimator.
    """
    L,ds=analysis(x,p,levels,ops);bands=ds+[L];qs=[];ks=[];logbs=[]
    for i,v in enumerate(bands):
        k0=str(i) if i<levels else 'coarse'
        logstep=p[k0+'.step']+math.log(q/128.)
        step=ops.exp(logstep)
        u=v/step
        k=ops.round_ste(u) if noise is None else u+noise[i]
        qs.append(k*step);ks.append(k);logbs.append(p[k0+'.prior']-logstep)
    rate=ops.sum(ops.laplace_bits(ks[-1],logbs[-1]))
    previous=ks[-1]
    for i in reversed(range(levels)):
        ctx=ops.context(previous,i==levels-1)
        # Conditional distribution learned from *decoded integer* coarser symbols.
        rate=rate+ops.sum(ops.laplace_bits(ks[i],logbs[i]+ctx*p[f'{i}.gain']))
        previous=ks[i]
    rec=synthesis(qs[-1],qs[:-1],p,ops)
    e=rec-x;mse=ops.mean(e*e)
    bpp=rate/(x.shape[0]*x.shape[1]*x.shape[2])
    lam=lambda_scale*(q/4.)**2/(128.**2)
    return mse+lam*bpp,mse,bpp


def laplace_numpy(u,lb):
    """Integrated zero-mean Laplace NLL and derivatives in bits."""
    b=np.exp(lb);a=np.abs(u);outside=a>=.5
    lo=np.exp(-np.maximum(0,.5-a)/b);hi=np.exp(-(.5+a)/b)
    mass=np.maximum(1-.5*(lo+hi),1e-15);t=-np.expm1(-1/b)
    r=np.where(outside,np.log(2)+(a-.5)/b-np.log(t),-np.log(mass))
    da=np.where(outside,1/b,.5*(lo-hi)/(b*mass))
    db=np.where(outside,-(a-.5)/b+np.exp(-1/b)/(b*t),.5*(lo*(.5-a)+hi*(.5+a))/(b*mass))
    c=np.log(2)
    return r/c,np.sign(u)*da/c,db/c


class NumpyOps:
    reshape=staticmethod(np.reshape)
    cat=staticmethod(np.concatenate)
    stack=staticmethod(np.stack)
    tanh=staticmethod(np.tanh)
    exp=staticmethod(np.exp)
    sum=staticmethod(np.sum)
    mean=staticmethod(np.mean)
    round_ste=staticmethod(np.rint)
    @staticmethod
    def laplace_bits(u,b):return laplace_numpy(u,b)[0]
    @staticmethod
    def context(k,coarse):return CONTEXT_LOG[context_index(k,coarse)][...,None]


class MLXOps:
    """Use the same graph on Apple Silicon instead of maintaining two models."""
    def __init__(self,mx):self.mx=mx
    def reshape(self,x,s):return self.mx.reshape(x,s)
    def cat(self,x,axis):return self.mx.concatenate(x,axis=axis)
    def stack(self,x,axis):return self.mx.stack(x,axis=axis)
    def tanh(self,x):return self.mx.tanh(x)
    def exp(self,x):return self.mx.exp(x)
    def sum(self,x):return self.mx.sum(x)
    def mean(self,x):return self.mx.mean(x)
    def round_ste(self,u):return u+self.mx.stop_gradient(self.mx.round(u)-u)
    def context(self,k,coarse):
        mx=self.mx;k=mx.stop_gradient(mx.round(k))
        if coarse:
            dx=k-mx.concatenate((k[:,:,:1],k[:,:,:-1]),axis=2)
            dy=k-mx.concatenate((k[:,:1],k[:,:-1]),axis=1)
            a=mx.sum(mx.abs(dx)+mx.abs(dy),axis=-1)/k.shape[-1]
        else:
            a=mx.sum(mx.abs(k),axis=-1)/k.shape[-1]
            a=mx.repeat(mx.repeat(a,2,axis=1),2,axis=2)
        b=mx.zeros_like(a)
        for threshold in CONTEXT_THRESHOLDS:b=b+(a>=threshold)
        v=mx.zeros_like(a)
        for i,value in enumerate(CONTEXT_LOG):v=mx.where(b==i,float(value),v)
        return mx.stop_gradient(v[...,None])
    def laplace_bits(self,u,lb):
        mx=self.mx;b=mx.exp(lb);a=mx.abs(u);outside=a>=.5
        # Stable 1-exp(-z) for tiny z, using only documented MLX primitives.
        def one_minus_exp(z):
            small=mx.minimum(z,.01)
            return mx.where(z<.01,small*(1-small*.5+small*small/6-small*small*small/24),1-mx.exp(-z))
        mass=mx.maximum(.5*(one_minus_exp(mx.maximum(0,.5-a)/b)+one_minus_exp((.5+a)/b)),1e-12)
        t=one_minus_exp(1/b)
        return mx.where(outside,math.log(2)+(a-.5)/b-mx.log(t),-mx.log(mass))/math.log(2)
