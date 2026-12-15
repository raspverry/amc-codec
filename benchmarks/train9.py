"""Train a small MLP on generated sources only; disjoint validation RNG seed.

No private source data or library weights; quantized weights are embedded in each
selected learned stream. Fixed initialization and NumPy Adam.
"""
import argparse,hashlib,json
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image,ImageDraw
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc9


def generated(seed,count,h=128,w=160):
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[:h,:w]
    for i in range(count):
        # Broad-spectrum procedurally generated textures and edges, not photos.
        z=np.zeros((h,w),float)
        for sigma,amp in [(0.6,3),(1.5,8),(4,14),(12,24),(32,40)]:
            t=gaussian_filter(rng.normal(size=(h,w)),sigma)
            z+=amp*t/max(t.std(),1e-6)*rng.uniform(.2,1.4)
        ang=rng.uniform(0,2*np.pi);freq=rng.uniform(.04,.8)
        z+=rng.uniform(0,30)*np.sin(freq*(xx*np.cos(ang)+yy*np.sin(ang))+rng.uniform(0,6))
        x=np.zeros((h,w,3),float)
        for k in range(3):
            a=rng.uniform(.35,1.2);x[...,k]=rng.uniform(65,185)+a*z+gaussian_filter(rng.normal(size=(h,w)),2)*rng.uniform(2,30)
        if i%3==0:
            d=(xx-w*.5)*np.cos(ang)+(yy-h*.5)*np.sin(ang)
            x+=(d>rng.uniform(-20,20))[...,None]*rng.uniform(-70,70,3)
        im=Image.fromarray(np.clip(x,0,255).astype(np.uint8))
        if i%3==1:
            dr=ImageDraw.Draw(im)
            for _ in range(5):
                x0,y0=int(rng.integers(0,w-10)),int(rng.integers(0,h-10))
                x1,y1=min(w-1,x0+int(rng.integers(8,50))),min(h-1,y0+int(rng.integers(8,50)))
                dr.ellipse((x0,y0,x1,y1),fill=tuple(map(int,rng.integers(0,256,3))))
        yield f'generated_{i:02}',np.asarray(im)


def dataset(seed,count):
    X=[];Y=[];L=[]
    rng=np.random.default_rng(seed+1)
    for i,(_,x) in enumerate(generated(seed,count)):
        _,lo,d=amc9.encode_base(x,(3,5,8)[i%3])
        f=amc9.features(lo).reshape(-1,amc9.DIM)
        t=(d-amc9.analytic(lo)).reshape(-1,9)
        idx=rng.choice(len(f),min(3000,len(f)),replace=False)
        X.append(f[idx]);Y.append(t[idx])
    return np.concatenate(X),np.concatenate(Y)


def train(X,Y,steps=1200,objective="mse"):
    rng=np.random.default_rng(901)
    X=X.astype(np.float32)/64;Y=Y.astype(np.float32)/64
    W=rng.normal(0,.15,(amc9.DIM,amc9.HIDDEN)).astype(np.float32)
    b=np.zeros(amc9.HIDDEN,np.float32)
    V=rng.normal(0,.06,(amc9.HIDDEN,amc9.OUT)).astype(np.float32)
    c=np.zeros(amc9.OUT,np.float32)
    params=[W,b,V,c];m=[np.zeros_like(p) for p in params];v=[np.zeros_like(p) for p in params]
    for i in range(1,steps+1):
        idx=rng.integers(0,len(X),512);x=X[idx];t=Y[idx]
        z=x@W+b;h=np.maximum(z,0);o=h@V+c
        e=o-t
        if objective=='rate':
            # Smooth log-magnitude penalty (entropy proxy), not actual rate.
            # s=2 pixels in normalized units; retain a small MSE term.
            ss=np.float32(2/64)
            g=(ss*e/(ss*ss+e*e)+.1*e)/np.float32(o.size)
        else:g=e*np.float32(2/o.size)
        dz=(g@V.T)*(z>0)
        grads=[x.T@dz+1e-5*W,dz.sum(0),h.T@g+1e-5*V,g.sum(0)]
        if objective=='rate':
            grads[0]+=3e-5*np.sign(W);grads[2]+=3e-5*np.sign(V)
        for p,mm,vv,grad in zip(params,m,v,grads):
            mm*=.9;mm+=.1*grad;vv*=.999;vv+=.001*grad*grad
            p-=np.float32(.002)*(mm/(1-.9**i))/(np.sqrt(vv/(1-.999**i))+1e-8)
    step=8 if objective=='rate' else 1
    return [np.clip(step*np.rint(p*amc9.SCALE/step),-32768,32767).astype('<i2') for p in params]


def stats(X,Y,model):
    W,b,V,c=[x.astype(np.int64) for x in model]
    h=np.maximum(amc9.rdiv(X.astype(np.int64)@W+64*b,64),0)
    o=np.clip(amc9.rdiv(64*(h@V+amc9.SCALE*c),amc9.SCALE**2),-128,128)
    e=Y.astype(np.int64)-o
    return dict(samples=len(X),analytic_detail_mse=float(np.mean(Y.astype(np.float64)**2)),learned_detail_mse=float(np.mean(e.astype(np.float64)**2)),
                analytic_mae=float(np.mean(np.abs(Y))),learned_mae=float(np.mean(np.abs(e))),
                analytic_log_proxy=float(np.mean(np.log2(1+(Y.astype(np.float64)/2)**2))),
                learned_log_proxy=float(np.mean(np.log2(1+(e.astype(np.float64)/2)**2))))


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('out/experiment9/model.bin'));p.add_argument('--steps',type=int,default=1200);p.add_argument('--objective',choices=('mse','rate'),default='mse')
    a=p.parse_args();a.out.parent.mkdir(parents=True,exist_ok=True)
    X,Y=dataset(912601,24);Xv,Yv=dataset(912699,8)
    model=train(X,Y,a.steps,a.objective);b=amc9.serialize_model(model);a.out.write_bytes(b)
    model=amc9.deserialize_model(b)
    r=dict(train_seed=912601,validation_seed=912699,train_images=24,validation_images=8,steps=a.steps,
           objective=a.objective,weight_q10_step=8 if a.objective=="rate" else 1,architecture=[amc9.DIM,amc9.HIDDEN,amc9.OUT],model_bytes=len(b),model_sha256=hashlib.sha256(b).hexdigest(),
           train=stats(X,Y,model),validation=stats(Xv,Yv,model))
    a.out.with_suffix('.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))


if __name__=='__main__':main()
