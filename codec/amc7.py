"""AMC7 experiment: learned nonlinear integer latent residual and conditional rANS.
The fitted Q8 weights and all model-selection tags are part of the bitstream.
No neural-network accuracy claim: this is a ridge-fitted nonlinear feature map.
"""
import argparse,struct,zlib
from pathlib import Path
import numpy as np
from PIL import Image
import amc as a1,amc3 as a3,amc4 as a4,amc5 as a5,amc6 as a6,rans
HEAD=a3.HEADER
MODES=['wave_context','wave_context_420','wave_context_pca','wave_context_adapt','wave_context_adapt_420']
NFEATURE=13

def align(x,shape):
    if x is None:return np.zeros(shape,np.int32)
    return np.asarray(x,np.int32)[np.ix_(np.minimum(np.arange(shape[0]),x.shape[0]-1),np.minimum(np.arange(shape[1]),x.shape[1]-1))]

def shift(x,dy,dx):
    return x[np.ix_(np.clip(np.arange(x.shape[0])+dy,0,x.shape[0]-1),np.clip(np.arange(x.shape[1])+dx,0,x.shape[1]-1))]

def features(lo,parent,siblings,shape):
    l=align(lo,shape);p=align(parent,shape);a=align(siblings[0] if len(siblings)>0 else None,shape);b=align(siblings[1] if len(siblings)>1 else None,shape)
    dx=shift(l,0,1)-l;dy=shift(l,1,0)-l;gx=dx+(l-shift(l,0,-1));gy=dy+(l-shift(l,-1,0));dxx=dx-(l-shift(l,0,-1));dyy=dy-(l-shift(l,-1,0))
    # Nonlinear gated context: a feature's sign and magnitude depend on decoded local orientation.
    g=np.where(abs(gx)>=abs(gy),p,0);h=np.where(abs(gx)<abs(gy),p,0)
    v=np.stack([np.ones(shape,np.int32),p,shift(p,0,-1),shift(p,-1,0),a,b,gx,gy,dxx,dyy,g,h,np.where(abs(a)>=abs(b),a,b)],axis=-1)
    return np.clip(v,-512,512).astype(np.int32)

def context_index(F):
    # Fixed log-scale buckets reconstructed without a transmitted per-pixel map.
    s=abs(F[...,1])+abs(F[...,4])+abs(F[...,5])+((abs(F[...,6])+abs(F[...,7])+abs(F[...,8])+abs(F[...,9])+3)//4)
    return np.searchsorted(np.array([1,2,4,8,16,32,64],np.int32),s,side='right').astype(np.uint8)

def fit(F,k):
    X=F.reshape(-1,NFEATURE).astype(np.float64);y=k.ravel().astype(np.float64)
    # Deterministic sampling for training only. Decoder doesn't need training data.
    stride=max(1,len(X)//24000);X=X[::stride];y=y[::stride]
    G=X.T@X;reg=max(float(np.trace(G))/NFEATURE*1e-4,1.);G.flat[::NFEATURE+1]+=reg
    w=np.linalg.solve(G,X.T@y);return np.clip(np.rint(256*w),-2048,2047).astype('<i2')

def predict(F,w):
    z=F.astype(np.int64)@w.astype(np.int64);return np.clip((z+128)//256,-32767,32767).astype(np.int32)

def grouped(k,idx):
    # Every context carries its own learned categorical table; all table bytes counted.
    flat=k.ravel();i=idx.ravel();u=a1.zig(flat)
    if int(u.max(initial=0))>65535:return None
    parts=[]
    for j in range(8):
        values=u[i==j];z=rans.enc(values)
        if z is None:return None
        parts.append(a3._len(z))
    return b''.join(parts)

def grouped_decode(z,idx):
    v=np.zeros(idx.size,np.uint32);i=idx.ravel();p=0
    for j in range(8):
        t,p=a3._take(z,p);m=i==j;v[m]=rans.dec(t,int(m.sum()))
    if p!=len(z):raise ValueError('conditional packet trailing')
    return a1.unzig(v).reshape(idx.shape)

def symbol_pack(k,o,parent,F):
    par=None if parent is None else parent[None];idx=context_index(F)
    # Fair exact-symbol competition with previous native arithmetic coder.
    cand=[b'\x00'+a5.pack(k[None],[o],par)]
    if k.size>=96 and k.any():
        g=grouped(k,idx)
        if g is not None:cand.append(b'\x01'+a3._len(g))
        if k.size>=256:
            w=fit(F,k);r=k-predict(F,w)
            cand.append(b'\x02'+w.tobytes()+a5.pack(r[None],[o],par))
            g=grouped(r,idx)
            if g is not None:cand.append(b'\x03'+w.tobytes()+a3._len(g))
    return min(cand,key=len)

def symbol_read(z,p,shape,o,parent,F):
    tag=z[p];p+=1;w=None
    if tag in (2,3):
        w=np.frombuffer(z[p:p+2*NFEATURE],'<i2');p+=2*NFEATURE
        if w.size!=NFEATURE or int(abs(w.astype(np.int32)).max())>2048:raise ValueError('predictor weights')
    if tag in (0,2):k,p=a5.unpack(z,p,(1,*shape),[o],None if parent is None else parent[None]);k=k[0]
    elif tag in (1,3):g,p=a3._take(z,p);k=grouped_decode(g,context_index(F))
    else:raise ValueError('latent tag')
    if w is not None:k=k+predict(F,w)
    return k,p

def proxy(lo,ks,h,w):
    # Causal integer orientation proxy, not the CDF 9/7 reconstructed image.
    a,b,c=[align(v,lo.shape) for v in ks];v=np.empty((h,w),np.int32)
    for dy,dx,sgn in [(0,0,(1,1,1)),(0,1,(-1,1,-1)),(1,0,(1,-1,-1)),(1,1,(-1,-1,1))]:
        sub=v[dy::2,dx::2];sub[:]=np.clip((lo+sgn[0]*a+sgn[1]*b+sgn[2]*c)[:sub.shape[0],:sub.shape[1]],-4096,4096)
    return v

def quant_step(q,c,o,l,sub,pf,F,adapt):
    s=a4.wstep(q,c,o,l,sub,pf)
    if not adapt:return s
    # Decoder-derived nonlinear finite-level local quantization widths. All side info implicit.
    table=np.array([.85,.88,.93,1.,1.04,1.10,1.18,1.24] if pf==0 else [1.15,1.10,1.04,1.,.95,.90,.85,.80])
    return np.maximum(.5,s*table[context_index(F)])

def wave_encode(x,q,c,sub,pf,adapt):
    a=a4.wave(x);h,w=a.shape;d=a1.dims(h,w,4);bands=a1.bands(h,w,4);_,sy,sx,l=bands[0];s=a4.wstep(q,c,0,l,sub,pf);lo=np.rint(a[sy,sx]/s).astype(np.int32);diff=np.diff(np.diff(lo,axis=1,prepend=0),axis=0,prepend=0);parts=[min([b'\x00'+a5.pack(lo[None],[0],predict=True),b'\x01'+a5.pack(diff[None],[0],predict=True)],key=len)];parents={};j=1
    for hh,ww,nh,nw in reversed(d):
        siblings=[]
        for _ in range(3):
            o,sy,sx,l=bands[j];j+=1;v=a[sy,sx];pm=a4.parent_map(parents.get(o),v.shape);F=features(lo,pm,siblings,v.shape);step=quant_step(q,c,o,l,sub,pf,F,adapt)
            k=a4.wquant(v,step,pm,.17 if pf==0 else .34);parts.append(symbol_pack(k,o,pm,F));siblings.append(k);parents[o]=k
        lo=proxy(lo,siblings,hh,ww)
    return b''.join(parts)

def wave_decode(z,p,h,w,q,c,sub,pf,adapt):
    d=a1.dims(h,w,4);bands=a1.bands(h,w,4);a=np.zeros((h,w),np.float64);_,sy,sx,l=bands[0];shape=a[sy,sx].shape;tag=z[p];p+=1;lo,p=a5.unpack(z,p,(1,*shape),[0]);lo=lo[0]
    if tag==1:lo=np.cumsum(np.cumsum(lo,axis=0,dtype=np.int32),axis=1,dtype=np.int32)
    elif tag!=0:raise ValueError('coarse tag')
    a[sy,sx]=lo*a4.wstep(q,c,0,l,sub,pf);parents={};j=1
    for hh,ww,nh,nw in reversed(d):
        siblings=[]
        for _ in range(3):
            o,sy,sx,l=bands[j];j+=1;shape=a[sy,sx].shape;pm=a4.parent_map(parents.get(o),shape);F=features(lo,pm,siblings,shape);step=quant_step(q,c,o,l,sub,pf,F,adapt);k,p=symbol_read(z,p,shape,o,pm,F);a[sy,sx]=k*step;siblings.append(k);parents[o]=k
        lo=proxy(lo,siblings,hh,ww)
    return a4.wave(a,inverse=True),p

def encode(x,q=12,mode='wave_context',profile=0):
    if x.dtype!=np.uint8 or x.ndim!=3 or x.shape[2] not in (3,4) or not 1<=q<=255 or profile not in (0,1) or mode not in MODES:raise ValueError('input')
    h,w,c=x.shape
    if not 1<=h*w<=a1.MAX_PIXELS:raise ValueError('dimensions')
    pca=mode.endswith('_pca');sub=mode.endswith('_420');adapt='_adapt' in mode;C=a4.matrix(x) if pca else a3.C;v=(x[...,:3].astype(np.float64)-128)@C.astype(np.float64).T
    parts=[C.tobytes()] if pca else []
    for i in range(3):parts.append(wave_encode(a3.down420(v[...,i]) if sub and i else v[...,i],q,i,sub,profile,adapt))
    if c==4:parts.append(a5.pack(x[...,3][None].astype(np.int32),[0],predict=True))
    body=b''.join(parts);return HEAD.pack(b'AMC7',w,h,c,MODES.index(mode),q,profile,len(body),zlib.crc32(body))+body

def decode(b):
    if b[:4]!=b'AMC7':return a6.decode(b)
    _,w,h,c,m,q,pf,nb,crc=HEAD.unpack_from(b)
    if not 1<=h*w<=a1.MAX_PIXELS or c not in (3,4) or m>=len(MODES) or not 1<=q<=255 or pf not in (0,1) or nb!=len(b)-HEAD.size:raise ValueError('header')
    z=b[HEAD.size:];p=0
    if zlib.crc32(z)!=crc:raise ValueError('CRC')
    mode=MODES[m];pca=mode.endswith('_pca');sub=mode.endswith('_420');adapt='_adapt' in mode;C=a3.C
    if pca:
        C=np.frombuffer(z[:36],'<f4').reshape(3,3).astype(np.float64);p=36
        if not np.isfinite(C).all() or np.max(abs(C@C.T-np.eye(3)))>1e-5:raise ValueError('PCA')
    v=[]
    for i in range(3):
        hh,ww=((h+1)//2,(w+1)//2) if sub and i else (h,w);a,p=wave_decode(z,p,hh,ww,q,i,sub,pf,adapt);v.append(a5.guide420(a,v[0],h,w,pf) if sub and i else a)
    rgb=np.clip(np.rint(np.stack(v,-1)@C+128),0,255).astype(np.uint8)
    if c==4:
        a,p=a5.unpack(z,p,(1,h,w),[0]);a=a[0]
        if a.min()<0 or a.max()>255:raise ValueError('alpha')
        rgb=np.concatenate((rgb,a[...,None].astype(np.uint8)),-1)
    if p!=len(z):raise ValueError('trailing')
    return rgb

def cli():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);e=s.add_parser('encode');e.add_argument('input');e.add_argument('output');e.add_argument('--q',type=int,default=12);e.add_argument('--mode',choices=MODES,default='wave_context');e.add_argument('--profile',type=int,choices=[0,1],default=0);d=s.add_parser('decode');d.add_argument('input');d.add_argument('output');a=p.parse_args()
    if a.cmd=='encode':
        im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'));b=encode(x,a.q,a.mode,a.profile);Path(a.output).write_bytes(b);print(len(b),'bytes')
    else:Image.fromarray(decode(Path(a.input).read_bytes())).save(a.output)
if __name__=='__main__':cli()
