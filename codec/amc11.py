"""AMC11: multiscale neural lifting, with actual rounded latent packets.
Reference decoder is NumPy; Apple Silicon training is optional.
"""
import argparse,base64,hashlib,json,math,struct,zlib
from pathlib import Path
import numpy as np
import zstandard as zs
from PIL import Image
import amc as a1,amc3 as a3,amc5,amc8,amc10,rans
from amc11_core import shapes,analysis,synthesis,NumpyOps,context_index,CONTEXT_LOG

HEAD=struct.Struct('<4sIIBBBBIIII')
MH=struct.Struct('<4sBBH')
Q12=4096
OPS=NumpyOps()


def model_packet(params,levels,width):
    s=shapes(levels,width)
    if set(params)!=set(s) or any(params[k].shape!=v for k,v in s.items()):raise ValueError('parameter shapes')
    parts=[MH.pack(b'M11Q',levels,width,0)]
    for k in s:
        a=np.asarray(params[k],np.float64)
        if not np.isfinite(a).all():raise ValueError('nonfinite model')
        parts.append(np.clip(np.rint(a*Q12),-32768,32767).astype('<i2').tobytes())
    return zs.ZstdCompressor(level=9).compress(b''.join(parts))


def read_model(b):
    n=zs.frame_content_size(b)
    if not MH.size<=n<=200000:raise ValueError('model length')
    raw=zs.ZstdDecompressor().decompress(b,max_output_size=n)
    magic,levels,width,res=MH.unpack_from(raw)
    if magic!=b'M11Q' or res:raise ValueError('model header')
    s=shapes(levels,width);p=MH.size;out={}
    for k,sh in s.items():
        size=2*math.prod(sh)
        if p+size>len(raw):raise ValueError('truncated parameters')
        out[k]=np.frombuffer(raw[p:p+size],'<i2').reshape(sh).astype(np.float64)/Q12;p+=size
        if k.endswith('.step') and np.max(np.abs(out[k]))>3.1:raise ValueError('step range')
        if k.endswith('.prior') and np.max(np.abs(out[k]))>7.:raise ValueError('prior range')
        if k.endswith('.gain') and np.max(np.abs(out[k]))>3.:raise ValueError('gain range')
    if p!=len(raw):raise ValueError('model trailing')
    return out,levels,width


def load_model(path):
    p=Path(path)
    if p.suffix=='.json':
        d=json.loads(p.read_text());b=base64.b64decode(d['model_base64'],validate=True)
        if hashlib.sha256(b).hexdigest()!=d['model_sha256']:raise ValueError('model hash')
    else:b=p.read_bytes()
    read_model(b);return b


def padded(x,levels):
    n=1<<levels;h,w=x.shape[:2]
    return np.pad((x[...,:3].astype(np.float64)-128)/128,((0,(-h)%n),(0,(-w)%n),(0,0)),mode='edge')[None]


def quant_params(p,name,q):
    step=np.exp(p[name+'.step'])*(q/128.)
    b=np.exp(p[name+'.prior'])/step
    ratio=np.clip(np.rint(np.exp(-.5/b)*32768),0,32767).astype('<i2')
    return step,ratio


def conditional_ratios(p,name,step):
    b=np.exp(p[name+'.prior'][None,:]+CONTEXT_LOG[:,None]*p[name+'.gain'][None,:])/step
    return np.clip(np.rint(np.exp(-.5/b)*32768),0,32767).astype('<i2')


def schedule(ctx,c):
    return (ctx[...,None].astype(np.uint32)*c+np.arange(c,dtype=np.uint32)).ravel()


def entropy_packet(k,ratio,ctx=None,conditional=None):
    # k is H,W,C; fixed Laplace prior transmits its ratio table, competing with
    # adaptive arithmetic coding and plain Zstandard. All decode the same symbols.
    if np.max(np.abs(k),initial=0)>32767:raise ValueError('latent symbol range')
    opt=[b'\x00'+amc5.pack(k.transpose(2,0,1),[i%8 for i in range(k.shape[-1])],predict=True),
         b'\x02'+amc8.pack_z(k.astype('<i2'))]
    u=amc10.zig(k).ravel();esc=u>=amc10.ESC
    ids=np.minimum(u,amc10.ESC).astype(np.uint32)
    payload=rans.enc_interleaved(ids,amc10.frequencies(ratio))
    tail=amc8.pack_z(k.ravel()[esc].astype('<i2')) if esc.any() else b''
    opt.append(b'\x01'+ratio.tobytes()+a3._len(payload)+tail)
    if ctx is not None and conditional is not None:
        payload=rans.enc_indexed(ids,schedule(ctx,k.shape[-1]),amc10.frequencies(conditional.ravel()))
        opt.append(b'\x03'+conditional.tobytes()+a3._len(payload)+tail)
    return min(opt,key=len)


def entropy_read(b,sh,ctx=None):
    if not b:raise ValueError('empty latent packet')
    tag=b[0];h,w,c=sh
    if tag==0:
        k,p=amc5.unpack(b,1,(c,h,w),[i%8 for i in range(c)])
        if p!=len(b):raise ValueError('latent trailing')
        return k.transpose(1,2,0)
    if tag==2:return amc8.unpack_z(b[1:],sh,'<i2').astype(np.int32)
    if tag not in (1,3):raise ValueError('entropy tag')
    count=8*c if tag==3 else c
    if len(b)<1+2*count+4:raise ValueError('truncated entropy model')
    ratio=np.frombuffer(b[1:1+2*count],'<i2')
    z,p=a3._take(b,1+2*count)
    if tag==1:ids=rans.dec_interleaved(z,h*w*c,amc10.frequencies(ratio)).astype(np.int32)
    else:
        if ctx is None or ctx.shape!=(h,w):raise ValueError('missing context schedule')
        ids=rans.dec_indexed(z,schedule(ctx,c),amc10.frequencies(ratio)).astype(np.int32)
    esc=ids==amc10.ESC;k=amc10.unzig(ids)
    if esc.any():k[esc]=amc8.unpack_z(b[p:],(int(esc.sum()),),'<i2')
    elif p!=len(b):raise ValueError('escape trailing')
    return k.reshape(sh)


def encode(x,q,model_bytes,shared=False,stats=None,latents=None):
    if x.ndim!=3 or x.dtype!=np.uint8 or x.shape[-1] not in (3,4) or not 1<=x.shape[0]*x.shape[1]<=a1.MAX_PIXELS or not 1<=q<=255:raise ValueError('input')
    p,levels,width=read_model(model_bytes);h,w,c=x.shape
    L,ds=analysis(padded(x,levels),p,levels,OPS) if latents is None else latents
    tree=[];tags=[]
    seq=[('coarse',L)]+[(str(i),ds[i]) for i in reversed(range(levels))]
    previous=None
    for name,v in seq:
        step,ratio=quant_params(p,name,q);k=np.rint(v[0]/step).astype(np.int32)
        if name=='coarse':ctx=None;cond=None
        else:
            ctx=context_index(previous[None],int(name)==levels-1)[0]
            cond=conditional_ratios(p,name,step)
        body=entropy_packet(k,ratio,ctx,cond);tree.append(a3._len(body));tags.append(body[0]);previous=k
    tree=b''.join(tree);mb=hashlib.sha256(model_bytes).digest() if shared else model_bytes
    alpha=amc8.pack_z(x[...,3]) if c==4 else b'';body=mb+tree+alpha
    if stats is not None:stats.update(model_bytes=len(mb),external_model_bytes=len(model_bytes) if shared else 0,latent_bytes=len(tree),entropy_tags=tags,levels=levels,width=width)
    return HEAD.pack(b'AM11',w,h,c,q,levels,int(shared),len(mb),len(tree),len(alpha),zlib.crc32(body))+body


def to_shared(blob,model_bytes):
    """Convert a standalone file to the equivalent shared-profile file."""
    magic,w,h,c,q,levels,flags,nm,nt,na,crc=HEAD.unpack_from(blob)
    body=blob[HEAD.size:]
    if magic!=b'AM11' or flags or nm!=len(model_bytes) or body[:nm]!=model_bytes or len(body)!=nm+nt+na or zlib.crc32(body)!=crc:
        raise ValueError('standalone model mismatch')
    body=hashlib.sha256(model_bytes).digest()+body[nm:]
    return HEAD.pack(magic,w,h,c,q,levels,1,32,nt,na,zlib.crc32(body))+body


def decode(blob,external_model=None):
    if len(blob)<HEAD.size:raise ValueError('short header')
    magic,w,h,c,q,levels,flags,nm,nt,na,crc=HEAD.unpack_from(blob);body=blob[HEAD.size:]
    if magic!=b'AM11' or not 1<=w*h<=a1.MAX_PIXELS or c not in (3,4) or not 1<=q<=255 or not 1<=levels<=4 or flags not in (0,1) or (c==4)!=(na>0) or nm<1 or nt<1 or len(body)!=nm+nt+na or zlib.crc32(body)!=crc:raise ValueError('header or CRC')
    if flags:
        if nm!=32 or external_model is None or hashlib.sha256(external_model).digest()!=body[:nm]:raise ValueError('external model hash')
        mb=external_model
    else:mb=body[:nm]
    model,ml,width=read_model(mb)
    if ml!=levels:raise ValueError('levels mismatch')
    ph=((h+(1<<levels)-1)//(1<<levels))*(1<<levels);pw=((w+(1<<levels)-1)//(1<<levels))*(1<<levels)
    # Padded dimensions are bounded before allocating.
    if ph*pw>a1.MAX_PIXELS*16:raise ValueError('padded dimensions')
    tree=body[nm:nm+nt];pos=0;ds=[None]*levels
    previous=None
    for name,hh,ww,cc in [('coarse',ph>>levels,pw>>levels,3)]+[(str(i),ph>>(i+1),pw>>(i+1),9) for i in reversed(range(levels))]:
        ctx=None if name=='coarse' else context_index(previous[None],int(name)==levels-1)[0]
        z,pos=a3._take(tree,pos);k=entropy_read(z,(hh,ww,cc),ctx);step,_=quant_params(model,name,q);previous=k
        v=(k*step)[None]
        if name=='coarse':L=v
        else:ds[int(name)]=v
    if pos!=nt:raise ValueError('trailing latent data')
    y=np.clip(np.rint(synthesis(L,ds,model,OPS)[0,:h,:w]*128+128),0,255).astype(np.uint8)
    if c==4:y=np.concatenate((y,amc8.unpack_z(body[-na:],(h,w,1),'u1')),-1)
    return y


def cli():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='op',required=True)
    e=s.add_parser('encode');d=s.add_parser('decode')
    for a in (e,d):
        a.add_argument('input',type=Path);a.add_argument('output',type=Path);a.add_argument('--model',type=Path)
    e.add_argument('--q',type=int,default=8);e.add_argument('--shared',action='store_true')
    a=p.parse_args();m=load_model(a.model) if a.model else None
    if a.op=='encode':
        if m is None:p.error('--model is required')
        im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'))
        a.output.write_bytes(encode(x,a.q,m,a.shared))
    else:Image.fromarray(decode(a.input.read_bytes(),m)).save(a.output)
if __name__=='__main__':cli()
