"""AV14: entropy-constrained learned vector quantization in AMC wavelet bands.

Vector alphabet (2x2 vectors, Q4 centroids) plus scalar escape path.
The model is either included in the file or a digest-matched research asset.
Independent per-band packets and actual pixel-domain RD selection.
"""
import argparse,hashlib,json,struct,zlib
from pathlib import Path
import numpy as np
import zstandard as zs
from PIL import Image
import amc as a1,amc3 as a3,amc4 as a4,amc5 as a5,amc8,amc10 as a10,amc12_rd as ar,ctx12,rans

K=64; G=6; Q=16; M=32
C_SH=(G,K,4);F_SH=(G,K+1);R_SH=(G,M+1)
MODEL_PATH=Path(__file__).with_name('amc14_model.json')
MODEL_BYTES=2*(np.prod(C_SH)+np.prod(F_SH)+np.prod(R_SH))
HEAD=struct.Struct('<4sIIBBIIII32s')
LAM=(.06,.18,.50)

def vectors(v):
    h,w=v.shape
    a=np.pad(v,((0,h%2),(0,w%2)),mode='edge')
    return a.reshape((h+1)//2,2,(w+1)//2,2).transpose(0,2,1,3).reshape(-1,4)

def unvector(a,h,w):
    return a.reshape((h+1)//2,(w+1)//2,2,2).transpose(0,2,1,3).reshape((h+1)//2*2,(w+1)//2*2)[:h,:w]

def group(c,o):return 3*int(c!=0)+o-1

def check(model):
    c,f,r=map(np.asarray,model)
    if c.shape!=C_SH or f.shape!=F_SH or r.shape!=R_SH or any(v.dtype.kind not in 'iu' for v in (c,f,r)):
        raise ValueError('AV14 model dimensions')
    if np.any(c.astype(np.int64)<-512) or np.any(c.astype(np.int64)>512) or np.any(c[:,0]) or np.any(f<1) or np.any(f>4096) or np.any(f.sum(axis=1)!=4096) or np.any(r<0) or np.any(r>65535):raise ValueError('AV14 model values')
    return c.astype('<i2'),f.astype('<u2'),r.astype('<u2')

def model_raw(m):
    return b''.join(z.tobytes() for z in check(m))

def model_hash(m):return hashlib.sha256(model_raw(m)).digest()

def from_raw(b):
    if len(b)!=MODEL_BYTES:raise ValueError('AV14 model length')
    n=2*np.prod(C_SH);k=n+2*np.prod(F_SH)
    return check((np.frombuffer(b[:n],'<i2').reshape(C_SH),np.frombuffer(b[n:k],'<u2').reshape(F_SH),np.frombuffer(b[k:],'<u2').reshape(R_SH)))

def load_model(path=MODEL_PATH):
    d=json.loads(Path(path).read_text());m=check((d['codewords_q4'],d['freq_q12'],d['scalar_rate_q8']))
    if model_hash(m).hex()!=d['sha256']:raise ValueError('AV14 model digest')
    return m

def scalar_rate(k,rates):
    a=abs(k.astype(np.int64));m=np.minimum(a,M);tail=np.maximum(a-M,0)
    return np.sum(rates[m]/256.+(a>0)+2*np.log2(1+tail),axis=-1)

def choose(v,cb,f,r,lamb):
    """Fixed CDF-derived rate proxy, squared Euclidean distortion + λR.
    Escape is ordinary scalar reconstruction. Encoder-only search.
    """
    v=v.astype(np.float32);c=cb.astype(np.float32)/Q
    k=np.rint(v).astype(np.int32)
    if np.max(np.abs(k),initial=0)>32767:raise ValueError('AV14 scalar exceed int16')
    rate=-np.log2(f.astype(np.float64)/4096);er=scalar_rate(k,r)+rate[0]
    d0=np.sum((v-k)**2,axis=-1)
    ids=np.empty(len(v),np.uint8);z=k.astype(np.float32)
    for start in range(0,len(v),8192):
        i=slice(start,min(start+8192,len(v)));a=v[i]
        d=np.maximum(np.sum(a*a,axis=1)[:,None]+np.sum(c*c,axis=1)[None]-2*a@c.T,0.)
        cost=d+lamb*rate[1:];j=np.argmin(cost,axis=1);v_cost=cost[np.arange(len(a)),j]
        yes=v_cost<d0[i]+lamb*er[i];ids[i]=np.where(yes,j+1,0)
        z[i]=np.where(yes[:,None],c[j],k[i])
    return ids,k,z

def index_packet(ids,sh,f):
    a=ids.reshape(sh).astype(np.uint8)
    opts=[b'\x00'+rans.enc_interleaved(ids,f[None]),b'\x01'+amc8.pack_z(a)]
    z=rans.enc(ids)
    if z is not None:opts.append(b'\x02'+z)
    opts.append(b'\x03'+a5.indexpack(a,cat=False))
    return min(opts,key=len)

def index_read(z,sh,f):
    n=int(np.prod(sh));t=z[0]
    if t==0:a=rans.dec_interleaved(z[1:],n,f[None]).reshape(sh)
    elif t==1:a=amc8.unpack_z(z[1:],sh,'u1')
    elif t==2:a=rans.dec(z[1:],n).reshape(sh)
    elif t==3:
        a,p=a5.indexread(z,1,sh)
        if p!=len(z):raise ValueError('AV14 index trailing')
    else:raise ValueError('AV14 index mode')
    if np.max(a,initial=0)>K:raise ValueError('AV14 index range')
    return a.ravel()

def escape_packet(k,o):
    if not len(k):return b''
    opts=[b'\x00'+amc8.pack_z(k.astype('<i2'))]
    v=k.T[:,None,:].astype(np.int32)
    opts.append(b'\x01'+a5.pack(v,[o]*4,predict=True))
    return min(opts,key=len)

def escape_read(z,n,o):
    if not n:
        if z:raise ValueError('AV14 nonempty escape')
        return np.empty((0,4),np.int32)
    if not z:raise ValueError('AV14 missing escape')
    if z[0]==0:return amc8.unpack_z(z[1:],(n,4),'<i2').astype(np.int32)
    if z[0]==1:
        a,p=a5.unpack(z,1,(4,1,n),[o]*4)
        if p!=len(z):raise ValueError('AV14 escape trailing')
        return a[:,0,:].T
    raise ValueError('AV14 escape mode')

def plane_encode(v,c,o,model,lamb):
    cb,f,r=model;g=group(c,o);h,w=v.shape;sh=((h+1)//2,(w+1)//2)
    vs=vectors(v);ids,k,z=choose(vs,cb[g],f[g],r[g],lamb)
    ix=index_packet(ids,sh,f[g]);es=escape_packet(k[ids==0],o)
    p=a3._len(ix)+a3._len(es)
    return p,unvector(z,h,w),int(np.sum(ids!=0)),len(ids)

def plane_decode(b,p,h,w,c,o,model):
    cb,f,_=model;g=group(c,o);sh=((h+1)//2,(w+1)//2)
    ix,p=a3._take(b,p);es,p=a3._take(b,p);ids=index_read(ix,sh,f[g])
    e=escape_read(es,int(np.sum(ids==0)),o)
    z=cb[g,np.maximum(ids.astype(np.int64)-1,0)].astype(np.float64)/Q;z[ids==0]=e
    return unvector(z,h,w),p

def vq_band(v,s,r,o,model,lamb):
    d=ar.quantstep(s,r);u=v/d;parts=[bytes((s,r,6))];out=[];n=t=0
    for c in range(3):
        p,y,a,b=plane_encode(u[...,c],c,o,model,lamb);parts.append(p);out.append(y);n+=a;t+=b
    return b''.join(parts),np.stack(out,-1)*d,n,t

def scalar_group_packet(k,o):
    if not len(k):return b''
    opts=[b'\x00'+a5.pack(k,[o]*len(k),predict=True),b'\x01'+amc8.pack_z(k.astype('<i2'))]
    # Native context mixture may profit from previously reconstructed
    # scalar channels in the same group; no external side context required.
    z=ctx12.best(k,[o]*len(k),mosaic=False)
    if z is not None:opts.append(b'\x02'+z)
    return min(opts,key=len)

def scalar_group_read(b,n,h,w,o):
    if not n:
        if b:raise ValueError('AV14 empty scalar group')
        return np.empty((0,h,w),np.int32)
    if not b:raise ValueError('AV14 missing scalar group')
    if b[0]==0:
        k,p=a5.unpack(b,1,(n,h,w),[o]*n)
        if p!=len(b):raise ValueError('AV14 scalar group trailing')
        return k
    if b[0]==1:return amc8.unpack_z(b[1:],(n,h,w),'<i2').astype(np.int32)
    if b[0]==2:return ctx12.decode(b[1:],(n,h,w),[o]*n)
    raise ValueError('AV14 scalar group tag')

def mixed_candidates(v,s,r,o,model,weights,oldk=None):
    """All six nontrivial scalar/VQ channel masks. Scalar planes are
    coded together, and VQ representations are independently selected.
    A channel mask is transmitted explicitly; no implicit encoder decision.
    """
    d=ar.quantstep(s,r);u=v/d
    k=np.rint(u).astype(np.int32).transpose(2,0,1) if oldk is None else oldk
    if np.max(abs(k),initial=0)>32767:return
    cache={}
    for mask in range(1,7):
        sc=[c for c in range(3) if not(mask>>c&1)]
        cache[mask]=a3._len(scalar_group_packet(k[sc],o))
    for weight in weights:
        enc=[plane_encode(u[...,c],c,o,model,weight) for c in range(3)]
        for mask in range(1,7):
            parts=[bytes((s,r,7,mask)),cache[mask]];ys=[]
            for c in range(3):
                if mask>>c&1:parts.append(enc[c][0]);ys.append(enc[c][1])
                else:ys.append(k[c])
            yield b''.join(parts),np.stack(ys,-1)*d
        yield bytes((s,r,6))+b''.join(z[0] for z in enc),np.stack([z[1] for z in enc],-1)*d

def read_band(z,h,w,o,model):
    if len(z)<3 or z[0] not in ar.STEPS or z[1]>=len(ar.RATIOS):raise ValueError('AV14 band steps')
    s,r,tag=z[:3];d=ar.quantstep(s,r)
    if tag not in (6,7):
        if tag in (4,5):raise ValueError('AV14 independent bands only')
        return ar.read_symbol(z[2:],(3,h,w),o).transpose(1,2,0)*d
    if o==0:raise ValueError('AV14 LL vector')
    p=3;out=[]
    if tag==7:
        if len(z)<4 or not 1<=z[3]<=6:raise ValueError('AV14 channel mask')
        mask=z[3];b,p=a3._take(z,4);n=3-mask.bit_count();scalar=scalar_group_read(b,n,h,w,o);j=0
    else:mask=7;scalar=None
    for c in range(3):
        if mask>>c&1:a,p=plane_decode(z,p,h,w,c,o,model)
        else:a=scalar[j];j+=1
        out.append(a)
    if p!=len(z):raise ValueError('AV14 plane trailing')
    return np.stack(out,-1)*d

def pack_file(w,h,c,parts,alpha,m,embedded):
    tree=b''.join(a3._len(p) for p in parts)
    md=zs.ZstdCompressor(level=12).compress(model_raw(m)) if embedded else b''
    body=md+tree+alpha
    return HEAD.pack(b'AV14',w,h,c,int(embedded),len(md),len(tree),len(alpha),zlib.crc32(body),model_hash(m))+body

def decode(b,model=None):
    if not b.startswith(b'AV14'):
        if b.startswith(b'AR12'):return ar.decode(b)
        raise ValueError('AV14 magic')
    if len(b)<HEAD.size:raise ValueError('AV14 header')
    magic,w,h,c,f,nm,nt,na,crc,d=HEAD.unpack_from(b);body=b[HEAD.size:]
    if not 1<=w*h<=a1.MAX_PIXELS or c not in (3,4) or f not in (0,1) or bool(nm)!=bool(f) or nm>MODEL_BYTES+256 or (c==4)!=(na>0) or nt<1 or len(body)!=nm+nt+na or zlib.crc32(body)!=crc:
        raise ValueError('AV14 header/body')
    if f:
        if zs.frame_content_size(body[:nm])!=MODEL_BYTES:raise ValueError('AV14 model content size')
        model=from_raw(zs.ZstdDecompressor().decompress(body[:nm],max_output_size=int(MODEL_BYTES)))
    elif model is None:model=load_model()
    model=check(model)
    if model_hash(model)!=d:raise ValueError('AV14 model digest')
    tree=body[nm:nm+nt];a=np.zeros((h,w,3),np.float64);p=0
    for o,sy,sx,l in a1.bands(h,w,4):
        z,p=a3._take(tree,p);a[sy,sx]=read_band(z,*a[sy,sx].shape[:2],o,model)
    if p!=len(tree):raise ValueError('AV14 tree trailing')
    y=a10.synth(a)
    if c==4:y=np.concatenate((y,amc8.unpack_z(body[-na:],(h,w,1),'u1')),-1)
    return y

def make_option(co,v,rec,z,sy,sx):
    e=rec-v
    q=ar.Option(z[0],z[1],None,z,float(np.sum(e**2)))
    return q,e

def refine(x,base,target=40.,model=None,embedded=False,stats=None,mixed=True):
    """Reoptimize detail vectors near a precomputed independent AR12 point.
    Always includes every original band, but candidate set is heuristic.
    """
    m=load_model() if model is None else check(model)
    h,w,c=x.shape
    if x.dtype!=np.uint8 or c not in (3,4) or base[:4]!=b'AR12':raise ValueError('AV14 input')
    y0=ar.decode(base)
    if y0.shape!=x.shape:raise ValueError('AV14 dimensions')
    body=base[ar.HEAD.size:];p=0;co=a10.transform(x);allopts=[];indices0=[];tests=0;wins=0
    for o,sy,sx,l in a1.bands(h,w,4):
        old,p=a3._take(body,p);v=co[sy,sx];rec=read_band(old,*v.shape[:2],o,m)
        orig,e=make_option(co,v,rec,old,sy,sx);opts=[(orig,e)]
        if o and v.shape[0]*v.shape[1]>=16:
            j=ar.STEPS.index(old[0]);steps=ar.STEPS[max(0,j-1):j+2]
            oldk=ar.read_symbol(old[2:],(3,*v.shape[:2]),o)
            for s in steps:
                if mixed:
                    gen=mixed_candidates(v,s,old[1],o,m,LAM,oldk if s==old[0] else None)
                else:gen=((z,y) for z,y,_,_ in (vq_band(v,s,old[1],o,m,weight) for weight in LAM))
                for z,y in gen:
                    tests+=1
                    q,err=make_option(co,v,y,z,sy,sx)
                    if len(z)<len(old):wins+=1
                    opts.append((q,err))
        allowed={id(q) for q in ar.pareto([v[0] for v in opts],lambda q:q.proxy)}
        allowed.add(id(orig));keep=[]
        for q,e in opts:
            if id(q) not in allowed:continue
            a=np.zeros_like(co);a[sy,sx]=e;q.error=ar.raw_synth(a).astype(np.float32)
            q.sse=float(np.sum(q.error.astype(np.float64)**2));keep.append(q)
        indices0.append(keep.index(orig));allopts.append(keep)
    alpha=body[p:] if c==4 else b''
    if c!=4 and p!=len(body):raise ValueError('AR12 trailing')
    ii,trace=ar.select(x[...,:3],allopts,target)
    # Compare actual decoder quality and total bytes with the all-original
    # band packet option. The outer family selects AR12 separately.
    def file(ii):
        return pack_file(w,h,c,[o[i].packet for o,i in zip(allopts,ii)],alpha,m,embedded)
    def distortion(z):
        y=decode(z,m);return float(np.mean((x[...,:3].astype(float)-y[...,:3])**2)),y
    z=file(ii);e,y=distortion(z);lim=65025*10**(-target/10)
    if e>lim: # float32 RD search is not authoritative for quality.
        z=file(indices0);e,y=distortion(z);ii=indices0
    if e>lim:raise ValueError('AV14 target not reached')
    if c==4 and not np.array_equal(y[...,3],x[...,3]):raise ValueError('AV14 alpha mismatch')
    if stats is not None:stats.update(trace,vq_trials=tests,vq_packets_smaller=wins,selected_vq_bands=sum(o[i].packet[2] in (6,7) for o,i in zip(allopts,ii)),selected_mixed_bands=sum(o[i].packet[2]==7 for o,i in zip(allopts,ii)),mixed=mixed,retained=sum(map(len,allopts)),decoded_mse=e,model_bytes=(HEAD.unpack_from(z)[5]),base_bytes=len(base),selected_bytes=len(z))
    return z

def reframe(b,model,embedded):
    # Same tree and exact image; separate embedded-weight accounting.
    magic,w,h,c,f,nm,nt,na,crc,d=HEAD.unpack_from(b);body=b[HEAD.size:]
    if magic!=b'AV14' or d!=model_hash(model) or len(body)!=nm+nt+na or zlib.crc32(body)!=crc:raise ValueError('AV14 reframe')
    tree=body[nm:nm+nt];alpha=body[-na:] if na else b'';p=0;parts=[]
    while p<len(tree):z,p=a3._take(tree,p);parts.append(z)
    return pack_file(w,h,c,parts,alpha,model,embedded)

def encode(x,target=40.,embedded=True,model=None):
    b=ar.encode(x,target);r=ar.recode(b);z=refine(x,b,target,model,embedded)
    return min((r,z),key=len)

def main():
    p=argparse.ArgumentParser(description=__doc__);ss=p.add_subparsers(dest='op',required=True)
    for op in ('encode','decode'):
        a=ss.add_parser(op);a.add_argument('input',type=Path);a.add_argument('output',type=Path)
        if op=='encode':a.add_argument('--target',type=float,default=40);a.add_argument('--fixed-model',action='store_true')
    a=p.parse_args()
    if a.op=='encode':
        im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'));a.output.write_bytes(encode(x,a.target,not a.fixed_model))
    else:Image.fromarray(decode(a.input.read_bytes())).save(a.output)
if __name__=='__main__':main()
