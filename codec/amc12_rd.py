"""AR12: image-specific band quantizer optimization in decoded RGB space.

Independent CDF 9/7 band packets, explicit steps and chroma ratios. No weights
or AVIF payload. Actual file bytes compete; all final pixels are verified.
"""
import argparse,dataclasses,math,zlib
from pathlib import Path
import numpy as np
from PIL import Image
import amc as a1,amc3 as a3,amc4 as a4,amc5 as a5,amc8,amc10 as a10,ctx12

HEAD=a3.HEADER
STEPS=(1,2,3,4,5,6,8,10,13,17,22,28,36,48,64,96,128,192,255)
RATIOS=(1.,1.5,2.5)
LAMBDAS=np.geomspace(1e-6,1.,36)

@dataclasses.dataclass
class Option:
    step:int
    ratio:int
    k:np.ndarray
    packet:bytes
    proxy:float
    error:np.ndarray=None
    sse:float=0.
    @property
    def rate(self):return len(self.packet)+4


def quantstep(step,ratio):return np.array([step,step*RATIOS[ratio],step*RATIOS[ratio]],np.float64)


def raw_synth(co):
    return np.stack([a4.wave(co[...,i],inverse=True) for i in range(3)],axis=-1)


def symbol_packet(k,o):
    # Legacy exact entropy and dictionary-coded signed planes compete.
    g=[o]*3
    options=[b'\x00'+a5.pack(k,g,predict=True),b'\x01'+amc8.pack_z(k.astype('<i2'))]
    if o==0:
        d=np.diff(np.diff(k,axis=1,prepend=0),axis=2,prepend=0)
        options.append(b'\x02'+a5.pack(d,g,predict=True))
    return min(options,key=len)


def read_symbol(z,shape,o,parent=None):
    tag=z[0]
    if tag==1:return amc8.unpack_z(z[1:],shape,'<i2').astype(np.int32)
    if tag==3:return ctx12.decode(z[1:],shape,[o]*3)
    if tag==4:
        if parent is None:raise ValueError('AR12 missing parent')
        return ctx12.decode(z[1:],shape,[o]*3,parent)
    if tag==5:
        if parent is None:raise ValueError('AR12 missing parent')
        k,p=a5.unpack(z,1,shape,[o]*3,parent)
        if p!=len(z):raise ValueError('AR12 parent trailing')
        return k
    if tag not in (0,2) or tag==2 and o!=0:raise ValueError('AR12 packet')
    k,p=a5.unpack(z,1,shape,[o]*3)
    if p!=len(z):raise ValueError('AR12 packet trailing')
    if tag==2:k=np.cumsum(np.cumsum(k,axis=1,dtype=np.int32),axis=2,dtype=np.int32)
    return k


def pareto(opts,key):
    # A preselection only: cross-band error can change which combination wins.
    out=[];best=float('inf')
    for v in sorted(opts,key=lambda t:(t.rate,key(t))):
        d=key(v)
        if d<best:out.append(v);best=d
    return out


def options(co,o,sy,sx):
    v=co[sy,sx];opts=[]
    for s in STEPS:
        for r in (0,1,2):
            # LL needs a finer color representation. Detail tests all ratios.
            if o==0 and r==2:continue
            d=quantstep(s,r);u=v/d
            for z in (0,1) if o else (0,):
                k=np.rint(u).astype(np.int32)
                if z:k[np.abs(u)<.72]=0
                k=k.transpose(2,0,1)
                if np.max(np.abs(k),initial=0)>32767:continue
                packet=bytes((s,r))+symbol_packet(k,o)
                e=k.transpose(1,2,0)*d-v
                opts.append(Option(s,r,k,packet,float(np.sum(e*e))))
    # Limit independent synthesis to Pareto candidates from coefficient SSE.
    # This is an explicit heuristic, not an exhaustive global optimum.
    opts=pareto(opts,lambda v:v.proxy)
    for t in opts:
        e=np.zeros_like(co);e[sy,sx]=t.k.transpose(1,2,0)*quantstep(t.step,t.ratio)-v
        t.error=raw_synth(e).astype(np.float32)
        t.sse=float(np.sum(t.error.astype(np.float64)**2))
    # Retain coefficient-domain Pareto candidates even if isolated pixel
    # distortion is dominated; cross terms can reverse that comparison.
    return opts


def total_error(bands,indices):
    e=np.zeros_like(bands[0][0].error,dtype=np.float64)
    for opts,i in zip(bands,indices):e+=opts[i].error
    return e


def pixel_mse(x,e):
    # C is orthonormal; normalized opponent-space synthesis is converted
    # to exact 8-bit RGB with ordinary clipping and rounding.
    y=np.clip(np.rint(x+e@a3.C),0,255)
    return float(np.mean((x-y)**2))


def select(x,bands,target):
    limit=65025*10**(-target/10);x=x.astype(np.float64)
    best=None;seen=set();initial_count=0
    for lam in LAMBDAS:
        ii=tuple(min(range(len(opts)),key=lambda j:opts[j].rate+lam*opts[j].sse) for opts in bands)
        if ii in seen:continue
        seen.add(ii);initial_count+=1
        e=total_error(bands,ii);m=pixel_mse(x,e);r=sum(opts[i].rate for opts,i in zip(bands,ii))
        if m<=limit and (best is None or r<best[0]):best=(r,m,list(ii),e)
    if best is None:
        ii=[min(range(len(o)),key=lambda j:o[j].sse) for o in bands];e=total_error(bands,ii);m=pixel_mse(x,e)
        if m>limit:raise ValueError('quality target not reached')
        best=(sum(o[i].rate for o,i in zip(bands,ii)),m,ii,e)
    initial_bytes=best[0]
    r,m,ii,e=best;accepted=0
    # Exact (before final float64 resynthesis) RGB quality checked for every
    # candidate substitution. Repeat because a change alters cross terms.
    for _ in range(4):
        changed=False
        order=sorted(range(len(bands)),key=lambda j:bands[j][ii[j]].rate,reverse=True)
        for j in order:
            opts=bands[j];old=opts[ii[j]];base=e-old.error
            for k in sorted(range(len(opts)),key=lambda k:opts[k].rate):
                v=opts[k]
                if v.rate>=old.rate:break
                new=base+v.error
                mse=pixel_mse(x,new)
                if mse<=limit:
                    r+=v.rate-old.rate;m=mse;ii[j]=k;e=new;accepted+=1;changed=True;break
        if not changed:break
    return ii,dict(lagrangian_candidates=initial_count,initial_tree_bytes=initial_bytes,optimized_tree_bytes=r,coordinate_accepts=accepted,predicted_mse=m)


def encode(x,target=40.,stats=None,entropy=True):
    if x.dtype!=np.uint8 or x.ndim!=3 or x.shape[2] not in (3,4) or not 1<=x.shape[0]*x.shape[1]<=a1.MAX_PIXELS or not 25<=target<=50:raise ValueError('AR12 input')
    h,w,c=x.shape;co=a10.transform(x);spec=a1.bands(h,w,4)
    bands=[options(co,o,sy,sx) for o,sy,sx,l in spec]
    indices,trace=select(x[...,:3],bands,target)
    parts=[];improved=0;oldsize=0;newsize=0
    for (o,sy,sx,l),opts,i in zip(spec,bands,indices):
        v=opts[i];p=v.packet;oldsize+=len(p)+4
        if entropy:
            z=ctx12.best(v.k,[o]*3)
            if z is not None:
                new=p[:2]+b'\x03'+z
                if len(new)<len(p):p=new;improved+=1
        newsize+=len(p)+4;parts.append(a3._len(p))
    if c==4:parts.append(amc8.pack_z(x[...,3]))
    b=b''.join(parts);blob=HEAD.pack(b'AR12',w,h,c,0,0,4,len(b),zlib.crc32(b))+b
    y=decode(blob);mse=float(np.mean((x[...,:3].astype(np.float64)-y[...,:3])**2))
    if mse>65025*10**(-target/10):
        # Float32 cache is a search acceleration only. Never claim the
        # requested floor unless the complete file actually decodes at it.
        raise ValueError('final decoded quality fell below target')
    if stats is not None:stats.update(trace,retained_candidates=sum(map(len,bands)),band_count=len(bands),entropy_improved_bands=improved,pre_entropy_tree=oldsize,post_entropy_tree=newsize,decoded_mse=mse,steps=[(opts[i].step,opts[i].ratio) for opts,i in zip(bands,indices)])
    return blob


def scaled_parent(previous,shape,s,r):
    """Express parent quantized coefficients in current integer step units.
    Ratios are exactly 2/2, 3/2, 5/2. Round signed magnitudes symmetrically.
    """
    if previous is None:return None
    k,ps,pr=previous;num=np.array([2,(2,3,5)[pr],(2,3,5)[pr]],np.int64)*ps
    den=np.array([2,(2,3,5)[r],(2,3,5)[r]],np.int64)*s
    p=np.stack([a4.parent_map(k[i],shape) for i in range(3)]).astype(np.int64)
    v=p*num[:,None,None];d=den[:,None,None]
    return (np.sign(v)*((abs(v)+d//2)//d)).astype(np.int32)


def recode(b,stats=None):
    """New same-symbol parent-conditioned alternatives; never enlarge."""
    magic,w,h,c,m,q,lev,nb,crc=HEAD.unpack_from(b);body=b[HEAD.size:]
    if magic!=b'AR12' or not 1<=w*h<=a1.MAX_PIXELS or c not in (3,4) or m or q or lev!=4 or len(body)!=nb or zlib.crc32(body)!=crc:raise ValueError('AR12 header')
    parents={};parts=[];p=0;improvements=0;trials=0
    for o,sy,sx,l in a1.bands(h,w,4):
        z,p=a3._take(body,p)
        if len(z)<3 or z[0] not in STEPS or z[1]>=len(RATIOS):raise ValueError('AR12 step')
        sh=(sy.stop-sy.start,sx.stop-sx.start);par=scaled_parent(parents.get(o),sh,z[0],z[1])
        k=read_symbol(z[2:],(3,*sh),o,par);parents[o]=(k,z[0],z[1]);new=z
        if par is not None:
            opts=[z,z[:2]+b'\x05'+a5.pack(k,[o]*3,par,predict=True)]
            v=ctx12.best(k,[o]*3,par)
            if v is not None:opts.append(z[:2]+b'\x04'+v)
            new=min(opts,key=len);trials+=len(opts)-1
            if len(new)<len(z):improvements+=1
        parts.append(a3._len(new))
    if c==4:parts.append(body[p:])
    elif p!=len(body):raise ValueError('AR12 trailing')
    body=b''.join(parts);result=HEAD.pack(magic,w,h,c,m,q,lev,len(body),zlib.crc32(body))+body
    if stats is not None:stats.update(parent_trials=trials,parent_improved_bands=improvements)
    return result if len(result)<len(b) else b


def decode(b):
    magic,w,h,c,m,q,lev,nb,crc=HEAD.unpack_from(b);body=b[HEAD.size:]
    if magic!=b'AR12' or not 1<=w*h<=a1.MAX_PIXELS or c not in (3,4) or m or q or lev!=4 or len(body)!=nb or zlib.crc32(body)!=crc:raise ValueError('AR12 header')
    a=np.zeros((h,w,3),np.float64);p=0;parents={}
    for o,sy,sx,l in a1.bands(h,w,4):
        z,p=a3._take(body,p)
        if len(z)<3 or z[0] not in STEPS or z[1]>=len(RATIOS):raise ValueError('AR12 step')
        sh=a[sy,sx].shape[:2];par=scaled_parent(parents.get(o),sh,z[0],z[1]);k=read_symbol(z[2:],(3,*sh),o,par)
        parents[o]=(k,z[0],z[1]);a[sy,sx]=k.transpose(1,2,0)*quantstep(z[0],z[1])
    y=a10.synth(a)
    if c==4:y=np.concatenate((y,amc8.unpack_z(body[p:],(h,w,1),'u1')),-1)
    elif p!=len(body):raise ValueError('AR12 trailing')
    return y


def cli():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='op',required=True)
    for op in ('encode','decode','recode'):
        a=s.add_parser(op);a.add_argument('input',type=Path);a.add_argument('output',type=Path)
        if op=='encode':a.add_argument('--target',type=float,default=40)
    a=p.parse_args()
    if a.op=='encode':
        im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'));a.output.write_bytes(encode(x,a.target))
    elif a.op=='decode':Image.fromarray(decode(a.input.read_bytes())).save(a.output)
    else:a.output.write_bytes(recode(a.input.read_bytes()))
if __name__=='__main__':cli()
