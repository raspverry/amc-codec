"""Joint transform/companding/step/prior training with analytic NumPy gradients.

The source generator is procedural, with distinct frozen train/validation seeds.
Quantization training uses additive uniform noise and integrated Laplace masses.
The actual encoder uses integer symbols, quantized weights, and discrete CDFs.
"""
import argparse,hashlib,json
from pathlib import Path
import sys
import numpy as np
from train9 import generated
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc10,amc,amc4


def laplace(u,b):
    """Bits and analytic derivatives w.r.t. latent u and log scale b."""
    a=np.abs(u);outside=a>=.5
    lo=np.exp(-np.maximum(0,.5-a)/b);hi=np.exp(-(.5+a)/b)
    p=np.maximum(1-.5*(lo+hi),1e-15)
    t=-np.expm1(-1/b)
    r=np.where(outside,np.log(2)+(a-.5)/b-np.log(t),-np.log(p))
    da=np.where(outside,1/b,.5*(lo-hi)/(b*p))
    db=np.where(outside,-(a-.5)/b+np.exp(-1/b)/(b*t),.5*(lo*(.5-a)+hi*(.5+a))/(b*p))
    return r/np.log(2),np.sign(u)*da/np.log(2),db/np.log(2)


def objective(X,W,lc,ld,lb,noise,lam=amc10.LAM):
    """Noise-relaxed orthogonal-transform objective and partial derivatives."""
    z=X@W;c=np.exp(lc);d=np.exp(ld);b=np.exp(lb)
    w=z/c;v=c*np.arcsinh(w);u=v/d;vn=v+d*noise
    y=c*np.sinh(vn/c);err=y-z
    rate,ru,rb=laplace(u+noise,b)
    dvz=1/np.sqrt(1+w*w);dvc=v-z*dvz;ch=np.cosh(vn/c)
    dz=2*err*(ch*dvz-1)+lam*ru*dvz/d
    dc=2*err*(y-vn*ch+ch*dvc)+lam*ru*dvc/d
    dd=2*err*ch*d*noise-lam*ru*u
    n=z.size
    return (float(np.mean(err*err+lam*rate)),[X.T@dz/n,dc.sum(0)/n,dd.sum(0)/n,lam*rb.sum(0)/n])


def data(seed,count):
    rng=np.random.default_rng(seed+7);rows=[]
    for i,(_,x) in enumerate(generated(seed,count,144,176)):
        co=amc10.transform(x)
        for o,sy,sx,l in amc.bands(*x.shape[:2],4):
            if not o:continue
            q=(4,6,9,13)[i%4];step=amc4.wstep(q,0,o,l,False,0)
            v=amc10.vectors(co[sy,sx]).reshape(-1,amc10.DIM)/step
            rows.append(v[rng.choice(len(v),min(len(v),500),replace=False)])
    return np.concatenate(rows).astype(np.float64)


def train(X,steps,rotate,seed=10021):
    rng=np.random.default_rng(seed);n=amc10.DIM
    W=np.eye(n);lc=np.full(n,np.log(6.));ld=np.zeros(n)
    lb=np.log(np.maximum(np.mean(np.abs(X),0),.3))
    params=[W,lc,ld,lb];M=[np.zeros_like(p) for p in params];V=[np.zeros_like(p) for p in params]
    trace=[]
    for i in range(1,steps+1):
        a=X[rng.integers(0,len(X),512)];noise=rng.uniform(-.5,.5,a.shape)
        loss,g=objective(a,*params,noise)
        if i%200==0:trace.append([i,loss])
        for j,(p,m,v,grad) in enumerate(zip(params,M,V,g)):
            if j==0 and not rotate:continue
            m*=.9;m+=.1*grad;v*=.999;v+=.001*grad*grad
            p-=.004*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-9)
        if rotate:
            U,_,T=np.linalg.svd(W,full_matrices=False);W[:]=U@T
        lc[:]=np.clip(lc,np.log(1.5),np.log(128))
        ld[:]=np.clip(ld,np.log(.45),np.log(2.))
        lb[:]=np.clip(lb,np.log(.12),np.log(64))
    return amc10.model_packet(*params),trace


def metrics(X,packet):
    model=amc10.read_model(packet);v=X.reshape(-1,1,amc10.DIM)
    k=amc10.learned_quant(v,model);y=amc10.learned_synth(k,model)
    enc=amc10.static_pack(k,model)
    assert np.array_equal(k,amc10.static_unpack(enc,k.shape,model))
    return dict(vectors=len(X),normalized_mse=float(np.mean((v-y)**2)),static_packet_bytes=len(enc),model_bytes=len(packet),
                measured_static_bits_per_coefficient=8*len(enc)/k.size,zero_fraction=float(np.mean(k==0)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('out/experiment10/models'));p.add_argument('--steps',type=int,default=1400)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    X=data(101061,32);Y=data(101077,8)
    for name,rotate in [('identity',False),('learned',True)]:
        b,trace=train(X,a.steps,rotate);(a.out/f'{name}.bin').write_bytes(b)
        r=dict(train_seed=101061,validation_seed=101077,train_images=32,validation_images=8,steps=a.steps,lambda_bits=amc10.LAM,
               rotation=rotate,model_bytes=len(b),model_sha256=hashlib.sha256(b).hexdigest(),train=metrics(X,b),validation=metrics(Y,b),training_trace=trace)
        (a.out/f'{name}.json').write_text(json.dumps(r,indent=2)+'\n');print(name,json.dumps(r),flush=True)
if __name__=='__main__':main()
