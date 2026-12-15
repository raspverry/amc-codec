"""AMC10: joint learned subband rotation, companding, quantization, and entropy.
Experimental 2x2 RGB/opponent-vector transform; actual interleaved rANS.
"""
import argparse,base64,hashlib,json,math,struct,zlib
from pathlib import Path
import numpy as np
from PIL import Image
import zstandard as zs
import amc as a1,amc3 as a3,amc4 as a4,amc5 as a5,amc8,rans

DIM=12
SCALE=16384
PARAM_SCALE=256
K=31
ALPHABET=2*K+2
ESC=ALPHABET-1
HEAD=struct.Struct('<4sIIBBBBIIII') # magic,w,h,c,q,mode,flags,model,tree,alpha,crc
MODES=('scalar','identity','learned','hybrid')
LAM=.10
STEP_MULT=(1.,1.5,2.,.75,1.25)
MODEL_RAW=2*(DIM*DIM+DIM*3)


def vectors(v):
    h,w=v.shape[:2];p=np.pad(v,((0,h%2),(0,w%2),(0,0)),mode='edge')
    return p.reshape((h+1)//2,2,(w+1)//2,2,3).transpose(0,2,1,3,4).reshape((h+1)//2,(w+1)//2,DIM)


def unvectors(v,h,w):
    return v.reshape((h+1)//2,(w+1)//2,2,2,3).transpose(0,2,1,3,4).reshape(2*((h+1)//2),2*((w+1)//2),3)[:h,:w]


def model_packet(W,logc,logd,logb):
    # Q14 matrix; Q8 natural logs of companding and step; Q15 exp(-1/(2b)).
    m=np.clip(np.rint(W*SCALE),-32768,32767).astype('<i2')
    c=np.rint(logc*PARAM_SCALE).astype('<i2');d=np.rint(logd*PARAM_SCALE).astype('<i2')
    ratio=np.clip(np.rint(np.exp(-.5/np.exp(logb))*32768),0,32767).astype('<i2')
    return zs.ZstdCompressor(level=9).compress(m.tobytes()+c.tobytes()+d.tobytes()+ratio.tobytes())


def frequencies(ratio):
    """Integer geometric recurrence approximates discretized Laplace; exact CDF."""
    Q=1<<32; out=[]
    for r in map(int,ratio):
        if not 0<=r<32768:raise ValueError('ratio')
        p0=Q-(Q*r//32768);r2=r*r
        p=((Q-Q*r2//(32768**2))*r//32768)//2
        weights=[p0]
        for _ in range(K):
            weights.extend([p,p]);p=p*r2//(32768**2)
        weights.append(max(0,Q-sum(weights)))
        den=sum(weights);budget=4096-ALPHABET
        f=[1+w*budget//den for w in weights]
        rem=[w*budget%den for w in weights]
        for j in sorted(range(ALPHABET),key=lambda i:(-rem[i],i))[:4096-sum(f)]:f[j]+=1
        assert sum(f)==4096 and min(f)>0
        out.append(f)
    return np.asarray(out,np.uint16)


def read_model(b):
    if zs.frame_content_size(b)!=MODEL_RAW:raise ValueError('model size')
    v=np.frombuffer(zs.ZstdDecompressor().decompress(b,max_output_size=MODEL_RAW),'<i2')
    W=v[:DIM*DIM].astype(np.float64).reshape(DIM,DIM)/SCALE
    logc,logd,ratio=v[DIM*DIM:].reshape(3,DIM)
    if np.max(np.abs(W.T@W-np.eye(DIM)))>.002 or np.any(np.abs(logc)>1800) or np.any(np.abs(logd)>512):raise ValueError('model parameters')
    c=np.exp(logc.astype(float)/PARAM_SCALE);d=np.exp(logd.astype(float)/PARAM_SCALE)
    return W,np.linalg.inv(W),c,d,ratio.astype(np.int32),frequencies(ratio)


def load_model(path):
    p=Path(path)
    if p.suffix=='.json':
        v=json.loads(p.read_text());b=base64.b64decode(v['model_base64'],validate=True)
        if hashlib.sha256(b).hexdigest()!=v['model_sha256']:raise ValueError('model hash')
    else:b=p.read_bytes()
    read_model(b);return b


def zig(k):
    x=np.asarray(k,np.int32)
    return np.where(x<=0,-2*x,2*x-1).astype(np.int32)


def unzig(u):
    u=np.asarray(u,np.int32)
    return np.where(u%2==0,-u//2,(u+1)//2).astype(np.int32)


def learned_quant(v,model,rd=True):
    W,I,c,d,_,f=model;z=v@W;u=c*np.arcsinh(z/c)/d
    nearest=np.rint(u).astype(np.int32)
    if not rd:return nearest
    # Candidates selected by exact reconstruction error in latent domain and
    # fixed-CDF symbol rate (escape cost is a conservative proxy).
    cand=np.stack((nearest,np.floor(u).astype(np.int32),np.ceil(u).astype(np.int32),np.zeros_like(nearest)))
    index=zig(cand);esc=index>=ESC;i=np.minimum(index,ESC)
    rate=-np.log2(f[np.arange(DIM),i].astype(np.float64)/4096)+16*esc
    recon=c*np.sinh(cand*d/c)
    score=(z[None]-recon)**2+LAM*rate
    return np.take_along_axis(cand,np.argmin(score,axis=0)[None],axis=0)[0]


def learned_synth(k,model):
    _,I,c,d,_,_=model
    return (c*np.sinh(k*d/c))@I


def scaled_frequencies(model,code):
    # Decoder uses only transmitted power-of-two scale index and Q15 ratio.
    if code==0:return model[-1]
    if not -2<=code<=2:raise ValueError('prior scale')
    r=[int(x) for x in model[-2]]
    for _ in range(abs(code)):
        r=[math.isqrt(x*32768) if code>0 else x*x//32768 for x in r]
    return frequencies(r)


def static_pack(k,model,scale=0):
    f=scaled_frequencies(model,scale);u=zig(k).ravel();esc=u>=ESC
    if np.max(np.abs(k),initial=0)>32767:raise ValueError('escape range')
    sid=np.minimum(u,ESC).astype(np.uint32)
    blob=rans.enc_interleaved(sid,f)
    tail=amc8.pack_z(k.ravel()[esc].astype('<i2')) if np.any(esc) else b''
    return a3._len(blob)+tail


def static_unpack(b,shape,model,scale=0):
    packet,p=a3._take(b,0)
    n=int(np.prod(shape));ids=rans.dec_interleaved(packet,n,scaled_frequencies(model,scale)).astype(np.int32)
    esc=ids==ESC;k=unzig(ids)
    if esc.any():k[esc]=amc8.unpack_z(b[p:],(int(esc.sum()),),'<i2')
    elif p!=len(b):raise ValueError('trailing escapes')
    return k.reshape(shape)


def enc_block(v,step,model,calibrate=False):
    X=vectors(v)/step
    k=learned_quant(X,model)
    # Fixed learned conditional rANS or existing adaptive model, with same symbols.
    adaptive=a5.pack(k.transpose(2,0,1),[i%3 for i in range(DIM)],predict=True)
    options=[b'\x02'+static_pack(k,model),b'\x03'+adaptive]
    if calibrate:
        for scale in (-2,-1,1,2):
            options.append(bytes((4,scale+2))+static_pack(k,model,scale))
        if np.array_equal(model[0],np.eye(DIM)):
            # Identity lanes can be put back on the original spatial grid.
            # Cropped padding symbols do not affect any retained sample.
            options.append(b'\x05'+a5.pack(unvectors(k,*v.shape[:2]).transpose(2,0,1),[0,1,2],predict=True))
    p=min(options,key=len)
    y=unvectors(learned_synth(k,model)*step,*v.shape[:2])
    return p,y


def enc_scalar(v,step,o,parent=None):
    # Same quantized reconstruction for direct vs LL differential packets.
    k=np.stack([a4.wquant(v[...,i],step,parent,.16) if o else np.rint(v[...,i]/step).astype(np.int32) for i in range(3)])
    par=None if parent is None else np.broadcast_to(parent,k.shape)
    b=b'\x00'+a5.pack(k,[o]*3,par,predict=True)
    if o==0:
        d=np.diff(np.diff(k,axis=2,prepend=0),axis=1,prepend=0)
        b=min((b,b'\x01'+a5.pack(d,[0]*3,predict=True)),key=len)
    return b,k.transpose(1,2,0)*step


def dec_band(b,h,w,step,o,model,parent):
    if not b:raise ValueError('empty band')
    t=b[0]
    if t==6:
        if len(b)<3 or not 1<=b[1]<len(STEP_MULT) or b[2]==6:raise ValueError('band step')
        return dec_band(b[2:],h,w,step*STEP_MULT[b[1]],o,model,parent)
    if t in (0,1):
        par=None if parent is None else np.broadcast_to(parent,(3,h,w))
        k,p=a5.unpack(b,1,(3,h,w),[o]*3,par)
        if p!=len(b):raise ValueError('scalar trailing')
        if t==1:
            if o!=0:raise ValueError('LL tag')
            k=np.cumsum(np.cumsum(k,axis=1,dtype=np.int32),axis=2,dtype=np.int32)
        return k.transpose(1,2,0)*step
    if t not in (2,3,4,5) or model is None or o==0:raise ValueError('block tag')
    sh=((h+1)//2,(w+1)//2,DIM)
    if t==2:k=static_unpack(b[1:],sh,model)
    elif t==4:
        if len(b)<2 or b[1] not in (0,1,3,4):raise ValueError('prior scale')
        k=static_unpack(b[2:],sh,model,b[1]-2)
    elif t==5:
        if not np.array_equal(model[0],np.eye(DIM)):raise ValueError('spatial identity mode')
        a,p=a5.unpack(b,1,(3,h,w),[0,1,2])
        if p!=len(b):raise ValueError('spatial map trailing')
        k=vectors(a.transpose(1,2,0))
    else:
        k,p=a5.unpack(b,1,(DIM,*sh[:2]),[i%3 for i in range(DIM)])
        if p!=len(b):raise ValueError('block trailing')
        k=k.transpose(1,2,0)
    return unvectors(learned_synth(k,model)*step,h,w)


def transform(x):
    c=(x[...,:3].astype(float)-128)@a3.C.T
    return np.stack([a4.wave(c[...,i]) for i in range(3)],axis=-1)


def synth(c):
    return np.clip(np.rint(np.stack([a4.wave(c[...,i],inverse=True) for i in range(3)],-1)@a3.C+128),0,255).astype(np.uint8)


def parent_scale(y,step):
    return np.rint(np.max(np.abs(y),axis=-1)/step).astype(np.int32)


def encode(x,q=8,mode='hybrid',model_bytes=None,stats=None,co=None,lam=LAM,calibrate=False,adapt_steps=False):
    if x.ndim!=3 or x.dtype!=np.uint8 or x.shape[-1] not in (3,4) or not 1<=x.shape[0]*x.shape[1]<=a1.MAX_PIXELS or not 1<=q<=255 or mode not in MODES:raise ValueError('input')
    model=read_model(model_bytes) if mode!='scalar' and model_bytes is not None else None
    if mode!='scalar' and model is None:raise ValueError('model required')
    if adapt_steps and mode!='hybrid':raise ValueError('adaptive steps use hybrid mode')
    h,w,ch=x.shape;co=transform(x) if co is None else co;parts=[];parents={};used=0;static=0;calibrated=0;bands=0;scaled=0
    for o,sy,sx,l in a1.bands(h,w,4):
        v=co[sy,sx];step=a4.wstep(q,0,o,l,False,0);parent=a4.parent_map(parents.get(o),v.shape[:2])
        if adapt_steps and o:
            options=[]
            for i in (0,3,4):
                p,rec=enc_scalar(v,step*STEP_MULT[i],o,parent)
                options.append((bytes((6,i))+p if i else p,rec,False,p[0],i))
            for i in (0,1,2):
                p,rec=enc_block(v,step*STEP_MULT[i],model,calibrate)
                options.append((bytes((6,i))+p if i else p,rec,True,p[0],i))
            b,y,learned_kind,tag,scale=min(options,key=lambda v0:np.sum(((v-v0[1])/step)**2)+lam*8*len(v0[0]))
            used+=int(learned_kind);static+=int(learned_kind and tag in (2,4))
            calibrated+=int(learned_kind and tag==4);scaled+=int(scale!=0)
        elif o and model is not None and mode!='hybrid':
            b,y=enc_block(v,step,model,calibrate);used+=1;static+=int(b[0] in (2,4));calibrated+=int(b[0]==4)
        else:
            b,y=enc_scalar(v,step,o,parent)
            if o and model is not None:
                p,rec=enc_block(v,step,model,calibrate)
                if np.sum(((v-rec)/step)**2)+lam*8*len(p)<np.sum(((v-y)/step)**2)+lam*8*len(b):
                    b,y=p,rec;used+=1;static+=int(b[0] in (2,4));calibrated+=int(b[0]==4)
        parents[o]=parent_scale(y,step);parts.append(a3._len(b));bands+=1
    tree=b''.join(parts);mb=model_bytes if used else b'';alpha=amc8.pack_z(x[...,3]) if ch==4 else b''
    body=mb+tree+alpha
    if stats is not None:stats.update(bands=bands,learned_bands=used,static_bands=static,calibrated_bands=calibrated,scaled_bands=scaled,model_bytes=len(mb),tree_bytes=len(tree))
    return HEAD.pack(b'AM10',w,h,ch,q,MODES.index(mode),0,len(mb),len(tree),len(alpha),zlib.crc32(body))+body


def decode(b):
    if len(b)<HEAD.size:raise ValueError('header')
    magic,w,h,c,q,m,flags,nm,nt,na,crc=HEAD.unpack_from(b)
    body=b[HEAD.size:]
    if magic!=b'AM10' or not 1<=w*h<=a1.MAX_PIXELS or c not in (3,4) or not 1<=q<=255 or m>=len(MODES) or flags or (c==4)!=(na>0) or len(body)!=nm+nt+na or zlib.crc32(body)!=crc:raise ValueError('header or CRC')
    if (m==0 and nm) or (m in (1,2) and not nm and w>=2 and h>=2):raise ValueError('model mode')
    model=read_model(body[:nm]) if nm else None;tree=body[nm:nm+nt];p=0;co=np.zeros((h,w,3),float);parents={}
    for o,sy,sx,l in a1.bands(h,w,4):
        v=co[sy,sx];step=a4.wstep(q,0,o,l,False,0);parent=a4.parent_map(parents.get(o),v.shape[:2])
        z,p=a3._take(tree,p);y=dec_band(z,*v.shape[:2],step,o,model,parent);co[sy,sx]=y;parents[o]=parent_scale(y,step)
    if p!=nt:raise ValueError('trailing bands')
    y=synth(co)
    if c==4:y=np.concatenate((y,amc8.unpack_z(body[-na:],(h,w,1),'u1')),-1)
    return y


def recalibrate(blob):
    """Recode only learned entropy packets. Quantized symbols are unchanged."""
    # Parse/validate outer format and compare decoded images in regression tests.
    if len(blob)<HEAD.size:raise ValueError('header')
    magic,w,h,c,q,m,flags,nm,nt,na,crc=HEAD.unpack_from(blob)
    body=blob[HEAD.size:]
    if magic!=b'AM10' or not 1<=w*h<=a1.MAX_PIXELS or len(body)!=nm+nt+na or zlib.crc32(body)!=crc:
        raise ValueError('header or CRC')
    if not nm:return blob
    model=read_model(body[:nm]);tree=body[nm:nm+nt];p=0;parts=[]
    for o,sy,sx,l in a1.bands(h,w,4):
        z,p=a3._take(tree,p)
        if not z:raise ValueError('empty band')
        if z[0] in (2,3,4,5):
            hh,ww=sy.stop-sy.start,sx.stop-sx.start
            sh=((hh+1)//2,(ww+1)//2,DIM)
            if z[0]==2:k=static_unpack(z[1:],sh,model)
            elif z[0]==4:
                if len(z)<2 or z[1] not in (0,1,3,4):raise ValueError('prior scale')
                k=static_unpack(z[2:],sh,model,z[1]-2)
            elif z[0]==5:
                if not np.array_equal(model[0],np.eye(DIM)):raise ValueError('spatial identity mode')
                a,j=a5.unpack(z,1,(3,hh,ww),[0,1,2])
                if j!=len(z):raise ValueError('spatial map trailing')
                k=vectors(a.transpose(1,2,0))
            else:
                k,j=a5.unpack(z,1,(DIM,*sh[:2]),[i%3 for i in range(DIM)])
                if j!=len(z):raise ValueError('trailing packet')
                k=k.transpose(1,2,0)
            options=[z,b'\x02'+static_pack(k,model)]
            for scale in (-2,-1,1,2):options.append(bytes((4,scale+2))+static_pack(k,model,scale))
            if np.array_equal(model[0],np.eye(DIM)):
                options.append(b'\x05'+a5.pack(unvectors(k,hh,ww).transpose(2,0,1),[0,1,2],predict=True))
            z=min(options,key=len)
        parts.append(a3._len(z))
    if p!=nt:raise ValueError('trailing bands')
    newtree=b''.join(parts);newbody=body[:nm]+newtree+body[nm+nt:]
    return HEAD.pack(magic,w,h,c,q,m,flags,nm,len(newtree),na,zlib.crc32(newbody))+newbody


def cli():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='op',required=True)
    e=s.add_parser('encode');d=s.add_parser('decode');r=s.add_parser('recode')
    for sub in (e,d,r):sub.add_argument('input',type=Path);sub.add_argument('output',type=Path)
    e.add_argument('--adapt-steps',action='store_true');e.add_argument('--calibrate',action='store_true');e.add_argument('--q',type=int,default=8);e.add_argument('--mode',choices=MODES,default='hybrid');e.add_argument('--model',type=Path)
    a=p.parse_args()
    if a.op=='encode':
        im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'));mb=load_model(a.model) if a.model else None
        a.output.write_bytes(encode(x,a.q,a.mode,mb,calibrate=a.calibrate,adapt_steps=a.adapt_steps))
    elif a.op=='decode':Image.fromarray(decode(a.input.read_bytes())).save(a.output)
    else:a.output.write_bytes(recalibrate(a.input.read_bytes()))
if __name__=='__main__':cli()
