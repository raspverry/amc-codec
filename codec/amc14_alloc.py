"""AQ14: quarter-unit anisotropic quantizer allocation.

Three independent band/color steps and explicit entropy packets. Original
AR12 packets remain valid. The search uses actual bytes plus RGB synthesis
error. Parent packets are re-encoded after selecting all quantizers.
"""
import argparse,struct,zlib
from pathlib import Path
import numpy as np
from PIL import Image
import amc as a1,amc3 as a3,amc4 as a4,amc5 as a5,amc8,amc10 as a10,amc12_rd as ar,ctx12

HEAD=ar.HEAD
QSTEP=struct.Struct('<3H')
MAX_STEP=255*10  # quarter units, equal to max AR12 chroma step

def read_header(z):
    if len(z)<3:raise ValueError('AQ14 band header')
    if z[0]:
        if z[0] not in ar.STEPS or z[1]>=len(ar.RATIOS):raise ValueError('AQ14 legacy step')
        q=np.rint(4*ar.quantstep(z[0],z[1])).astype(np.int64)
        return q,z[:2],z[2:]
    if len(z)<8:raise ValueError('AQ14 step header')
    q=np.array(QSTEP.unpack_from(z,1),np.int64)
    if np.any(q<1) or np.any(q>MAX_STEP):raise ValueError('AQ14 step range')
    return q,z[:7],z[7:]

def step_header(q):
    q=np.asarray(q,np.int64)
    if q.shape!=(3,) or np.min(q)<1 or np.max(q)>MAX_STEP:raise ValueError('AQ14 steps')
    # Keep the compact AR12 header when its representation is available.
    if q[0]%4==0 and int(q[0]//4) in ar.STEPS:
        for r in range(len(ar.RATIOS)):
            if np.array_equal(q,np.rint(4*ar.quantstep(int(q[0]//4),r)).astype(np.int64)):return bytes((int(q[0]//4),r))
    return b'\x00'+QSTEP.pack(*map(int,q))

def parent(previous,sh,q):
    if previous is None:return None
    k,old=previous
    p=np.stack([a4.parent_map(v,sh) for v in k]).astype(np.int64);v=p*old[:,None,None];d=q[:,None,None]
    return (np.sign(v)*((abs(v)+d//2)//d)).astype(np.int32)

def get_options(q):
    # Deterministic quarter-unit local moves and paired channel trade-offs.
    q=np.asarray(q,np.int64);opts={tuple(q)}
    for c in range(3):
        for mult in (.83,.92,.97,1.03,1.09,1.22):
            new=q.copy();new[c]=int(np.clip(np.rint(q[c]*mult),1,MAX_STEP));opts.add(tuple(new))
    for v in ((.93,1.15,1.15),(1.09,.87,.87),(1,.84,1.18),(1,1.18,.84),(.9,1.2,1.0),(.9,1.,1.2)):
        opts.add(tuple(np.clip(np.rint(q*np.array(v)),1,MAX_STEP).astype(np.int64)))
    return sorted(opts)

def k_quant(v,q,dead):
    u=v/(q/4);k=np.rint(u).astype(np.int32)
    if dead:k[abs(u)<.72]=0
    return k.transpose(2,0,1)

def make(co,base,sy,sx,o):
    v=co[sy,sx];q,h,z=read_header(base)
    k=ar.read_symbol(z,(3,*v.shape[:2]),o);old=ar.Option(int(q[0]),0,k,base,float(np.sum((k.transpose(1,2,0)*(q/4)-v)**2)))
    opts=[old];seen={base}
    for qq in get_options(q):
        qq=np.array(qq)
        for d in ((False,True) if o else (False,)):
            kk=k_quant(v,qq,d)
            if np.max(abs(kk),initial=0)>32767:continue
            p=step_header(qq)+ar.symbol_packet(kk,o)
            if p in seen:continue
            seen.add(p);e=kk.transpose(1,2,0)*(qq/4)-v
            opts.append(ar.Option(int(qq[0]),0,kk,p,float(np.sum(e*e))))
    # Preselected by actual independent packet length and coefficient SSE.
    keep=ar.pareto(opts,lambda t:t.proxy)
    if not any(t is old for t in keep):keep.append(old)
    for t in keep:
        qq,_,_=read_header(t.packet);e=np.zeros_like(co);e[sy,sx]=t.k.transpose(1,2,0)*(qq/4)-v
        t.error=ar.raw_synth(e).astype(np.float32);t.sse=float(np.sum(t.error.astype(float)**2))
    return keep,next(i for i,t in enumerate(keep) if t is old),len(opts)

def best_packet(k,o,par,b):
    q,h,z=read_header(b)
    # The selected independent candidate always remains available.
    opts=[b,h+ar.symbol_packet(k,o)]
    v=ctx12.best(k,[o]*3,mosaic=False)
    if v is not None:opts.append(h+b'\x03'+v)
    if par is not None:
        opts.append(h+b'\x05'+a5.pack(k,[o]*3,par,predict=True))
        v=ctx12.best(k,[o]*3,par,mosaic=False)
        if v is not None:opts.append(h+b'\x04'+v)
    return min(opts,key=len)

def decode(b):
    magic,w,h,c,m,q,lev,nb,crc=HEAD.unpack_from(b);body=b[HEAD.size:]
    if magic not in (b'AQ14',b'AR12') or not 1<=w*h<=a1.MAX_PIXELS or c not in (3,4) or m or q or lev!=4 or len(body)!=nb or zlib.crc32(body)!=crc:raise ValueError('AQ14 header')
    a=np.zeros((h,w,3),np.float64);p=0;parents={}
    for o,sy,sx,l in a1.bands(h,w,4):
        z,p=a3._take(body,p);q,_,z=read_header(z);sh=a[sy,sx].shape[:2]
        par=parent(parents.get(o),sh,q);k=ar.read_symbol(z,(3,*sh),o,par)
        parents[o]=(k,q);a[sy,sx]=k.transpose(1,2,0)*(q/4)
    y=a10.synth(a)
    if c==4:y=np.concatenate((y,amc8.unpack_z(body[p:],(h,w,1),'u1')),-1)
    elif p!=len(body):raise ValueError('AQ14 trailing')
    return y

def refine(x,base,target=40,stats=None):
    if base[:4]!=b'AR12':raise ValueError('AQ14 requires independent AR12')
    y=ar.decode(base);h,w,c=x.shape
    if y.shape!=x.shape or x.dtype!=np.uint8:raise ValueError('AQ14 source dimensions')
    body=base[HEAD.size:];co=a10.transform(x);p=0;spec=a1.bands(h,w,4);bands=[];orig=[];n=0
    for o,sy,sx,l in spec:
        z,p=a3._take(body,p);o1,index,c1=make(co,z,sy,sx,o);bands.append(o1);orig.append(index);n+=c1
    alpha=body[p:] if c==4 else b''
    if c!=4 and p!=len(body):raise ValueError('AQ14 trailing')
    ii,trace=ar.select(x[...,:3],bands,target)
    def build(ids):
        parents={};parts=[];changed=0
        for (o,sy,sx,l),options,i in zip(spec,bands,ids):
            t=options[i];q,_,_=read_header(t.packet);par=parent(parents.get(o),t.k.shape[1:],q);parents[o]=(t.k,q)
            z=best_packet(t.k,o,par,t.packet);parts.append(a3._len(z));changed+=int(z[0]==0)
        bd=b''.join(parts)+alpha;b=HEAD.pack(b'AQ14',w,h,c,0,0,4,len(bd),zlib.crc32(bd))+bd
        y=decode(b);err=float(np.mean((x[...,:3].astype(float)-y[...,:3])**2))
        if c==4 and not np.array_equal(y[...,3],x[...,3]):raise ValueError('AQ14 alpha mismatch')
        return b,err,changed
    z,e,changed=build(ii);lim=65025*10**(-target/10)
    if e>lim:z,e,changed=build(orig)
    if e>lim:raise ValueError('AQ14 quality floor')
    if stats is not None:stats.update(trace,trial_packets=n,retained=sum(map(len,bands)),anisotropic_bands=changed,selected_bytes=len(z),decoded_mse=e)
    return z

def encode(x,target=40):
    b=ar.encode(x,target);r=ar.recode(b);z=refine(x,b,target)
    return min((r,z),key=len)

def main():
    p=argparse.ArgumentParser(description=__doc__);ss=p.add_subparsers(dest='op',required=True)
    for op in ('encode','decode'):
        a=ss.add_parser(op);a.add_argument('input',type=Path);a.add_argument('output',type=Path)
        if op=='encode':a.add_argument('--target',type=float,default=40)
    a=p.parse_args()
    if a.op=='encode':
        im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'));a.output.write_bytes(encode(x,a.target))
    else:Image.fromarray(decode(a.input.read_bytes())).save(a.output)
if __name__=='__main__':main()
