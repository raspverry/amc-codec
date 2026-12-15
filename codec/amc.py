"""AMC1 experimental codec. RGB/RGBA uint8; no pretrained model or AVIF inside.
Requires numpy, scipy, zstandard, Pillow. All bytes (headers+CRC+corrections) count.
"""
import argparse, struct, zlib, io, math
from pathlib import Path
import numpy as np
import zstandard as zs
import rans
from PIL import Image
from scipy.fft import dctn, idctn

HEADER = struct.Struct('<4sIIBBBBII')  # magic,w,h,channels,mode,q,levels,body bytes,crc
PACK = struct.Struct('<BBI') # reorder, packing, compressed byte count
MAX_PIXELS = 16_000_000
ZC = zs.ZstdCompressor(level=7)
ZD = zs.ZstdDecompressor()

def rgb_to_ycg(x):
    r,g,b=np.moveaxis(x.astype(np.int32),-1,0)
    co=r-b; t=b+(co>>1); cg=g-t; y=t+(cg>>1)
    return np.stack((y,co,cg),-1)
def ycg_to_rgb(x):
    y,co,cg=np.moveaxis(x.astype(np.int32),-1,0)
    t=y-(cg>>1); g=cg+t; b=t-(co>>1); r=co+b
    return np.stack((r,g,b),-1)

def lift(x, axis, inverse=False):
    """CDF 5/3 reversible integer lifting; symmetric boundary."""
    a=np.moveaxis(x,axis,-1).astype(np.int32,copy=True); n=a.shape[-1]
    if n<2:return np.moveaxis(a,-1,axis)
    ne=(n+1)//2; no=n//2
    k=np.arange(no); kr=np.minimum(k+1,ne-1)
    l=np.maximum(np.arange(ne)-1,0); h=np.minimum(np.arange(ne),no-1)
    if not inverse:
        e=a[...,::2]; o=a[...,1::2]
        d=o-((e[...,k]+e[...,kr])>>1)
        s=e+((d[...,l]+d[...,h]+2)>>2)
        out=np.concatenate((s,d),axis=-1)
    else:
        s=a[...,:ne]; d=a[...,ne:]
        e=s-((d[...,l]+d[...,h]+2)>>2)
        o=d+((e[...,k]+e[...,kr])>>1)
        out=np.empty_like(a);out[...,::2]=e;out[...,1::2]=o
    return np.moveaxis(out,-1,axis)
def dims(h,w,L):
    out=[]
    for _ in range(L):
        if h<2 or w<2:break
        nh,nw=(h+1)//2,(w+1)//2
        out.append((h,w,nh,nw));h,w=nh,nw
    return out
def wave(x,L,inverse=False):
    a=x.astype(np.int32,copy=True)
    dd=dims(*a.shape,L)
    for h,w,nh,nw in (dd[::-1] if inverse else dd):
        z=a[:h,:w]
        a[:h,:w]=lift(lift(z,0,True),1,True) if inverse else lift(lift(z,1),0)
    return a
def bands(h,w,L):
    dd=dims(h,w,L)
    if not dd:return [(0,slice(0,h),slice(0,w),0)]
    _,_,nh,nw=dd[-1]
    out=[(0,slice(0,nh),slice(0,nw),len(dd))]
    for i in reversed(range(len(dd))):
        h,w,nh,nw=dd[i]
        out.extend([(1,slice(0,nh),slice(nw,w),i),(2,slice(nh,h),slice(0,nw),i),(3,slice(nh,h),slice(nw,w),i)])
    return out

def context(parent,shape):
    """No transmitted map: bins derived only from previous decoded parent symbols."""
    if parent is None:return None
    yy=np.minimum(np.arange(shape[0])//2,parent.shape[0]-1)
    xx=np.minimum(np.arange(shape[1])//2,parent.shape[1]-1)
    p=np.abs(parent[np.ix_(yy,xx)])
    return np.minimum(p,3).astype(np.uint8).ravel()

def reorder(a,mode,ctx):
    if mode==0:return a.ravel()
    if mode==1:return np.diff(a,axis=1,prepend=0).ravel()
    if mode==2:return np.diff(a,axis=0,prepend=0).ravel()
    flat=a.ravel()
    return np.concatenate([flat[ctx==i] for i in range(4)])
def restore(v,shape,mode,ctx):
    if mode==0:return v.reshape(shape)
    if mode in (1,2):return np.cumsum(v.reshape(shape),axis=1 if mode==1 else 0,dtype=np.int32)
    out=np.empty_like(v);n=0
    for i in range(4):
        m=ctx==i;k=int(m.sum());out[m]=v[n:n+k];n+=k
    return out.reshape(shape)
def zig(v):
    v=v.astype(np.int32)
    return ((v<<1)^(v>>31)).astype(np.uint32)
def unzig(u):return ((u>>1).astype(np.int32)^-(u&1).astype(np.int32))
def unpack_raw(raw,n,k):
    if k==0:
        if len(raw)!=n:raise ValueError('bad uint8 length')
        return np.frombuffer(raw,np.uint8).astype(np.uint32)
    if k==1:
        if len(raw)!=2*n:raise ValueError('bad uint16 length')
        a=np.frombuffer(raw,np.uint8).reshape(2,n).astype(np.uint32)
        return a[0]+(a[1]<<8)
    if k==2:
        if len(raw)!=4*n:raise ValueError('bad uint32 length')
        return np.frombuffer(raw,'<u4')
    bits=k-2
    if not (1<=bits<=32):raise ValueError('bad bitplane count')
    size=(n+7)//8
    if len(raw)!=size*bits:raise ValueError('bad bitplane length')
    b=np.frombuffer(raw,np.uint8).reshape(bits,size)
    arr=np.zeros(n,np.uint32)
    for i in range(bits):arr|=np.unpackbits(b[i],bitorder='little',count=n).astype(np.uint32)<<i
    return arr
def packet(a,ctx=None,adaptive=True,ans=False):
    """Rate competition between identity, row/column prediction and parent grouping.
    Exact serialized size determines the winner. Payload uses generic Zstandard.
    """
    best=None
    for m in ([0,1,2]+([3] if ctx is not None else []) if adaptive else [0]):
        u=zig(reorder(a,m,ctx));maxv=int(u.max(initial=0));bits=max(1,maxv.bit_length())
        variants=[]
        if bits<=8:variants.append((0,u.astype(np.uint8).tobytes()))
        elif bits<=16:
            variants.append((1,np.stack((u&255,u>>8)).astype(np.uint8).tobytes()))
        else:variants.append((2,u.astype('<u4').tobytes()))
        if adaptive:
            variants.append((bits+2,b''.join(np.packbits((u>>i)&1,bitorder='little').tobytes() for i in range(bits))))
        for kind,raw in variants:
            comp=ZC.compress(raw);p=PACK.pack(m,kind,len(comp))+comp
            if best is None or len(p)<len(best):best=p
        if ans:
            sizes=[int((ctx==i).sum()) for i in range(4)] if m==3 else [len(u)]
            comp=rans.enc_groups(u,sizes)
            if comp is not None:
                p=PACK.pack(m,35,len(comp))+comp
                if len(p)<len(best):best=p
    return best
def read_packet(body,pos,shape,ctx=None):
    m,k,s=PACK.unpack_from(body,pos);pos+=PACK.size
    n=int(np.prod(shape))
    if m>3 or (m==3 and ctx is None) or s>len(body)-pos:raise ValueError('bad packet')
    if k==35:
        sizes=[int((ctx==i).sum()) for i in range(4)] if m==3 else [n]
        v=unzig(rans.dec_groups(body[pos:pos+s],sizes))
        return restore(v,shape,m,ctx),pos+s
    expected=n if k==0 else 2*n if k==1 else 4*n if k==2 else ((n+7)//8)*(k-2)
    if k>34 or expected<0:raise ValueError('bad packing')
    raw=ZD.decompress(body[pos:pos+s],max_output_size=expected)
    return restore(unzig(unpack_raw(raw,n,k)),shape,m,ctx),pos+s

def qround(a,step):
    return np.sign(a)*((np.abs(a)+step//2)//step)
def step_for(q,c,o,l):
    if q==1:return 1
    # Low frequencies retained; finer chroma detail can be coarser.
    scale=(0.35 if o==0 else (0.88**l)*(1.20 if o==3 else 1.0))
    cs=1 if c==0 else (1.3 if o==0 else 1.55)
    return max(1,int(round(q*scale*cs)))

def wav_encode(rgb,q,L,adaptive=True,use_ctx=True,ans=False):
    y=rgb_to_ycg(rgb);h,w,_=rgb.shape;parts=[];recon=np.empty_like(y)
    for c in range(3):
        a=wave(y[...,c],L);b=np.zeros_like(a);parents={}
        for o,sy,sx,l in bands(h,w,L):
            step=step_for(q,c,o,l);v=qround(a[sy,sx],step)
            ctx=context(parents.get(o),v.shape) if use_ctx else None
            parts.append(packet(v,ctx,adaptive,ans));parents[o]=v;b[sy,sx]=v*step
        recon[...,c]=wave(b,L,True)
    return b''.join(parts),np.clip(ycg_to_rgb(recon),0,255).astype(np.uint8)
def wav_decode(body,pos,h,w,q,L):
    y=np.empty((h,w,3),np.int32)
    for c in range(3):
        b=np.zeros((h,w),np.int32);parents={}
        for o,sy,sx,l in bands(h,w,L):
            ctx=context(parents.get(o),b[sy,sx].shape)
            v,pos=read_packet(body,pos,b[sy,sx].shape,ctx);parents[o]=v
            b[sy,sx]=v*step_for(q,c,o,l)
        y[...,c]=wave(b,L,True)
    return np.clip(ycg_to_rgb(y),0,255).astype(np.uint8),pos

def dct_steps(q,c,n):
    yy,xx=np.indices((n,n))
    # Orthonormal DCT coefficients; high-frequency radial weighting.
    return np.maximum(1,np.rint(q*(0.55+0.11*(xx+yy)+0.014*(xx*xx+yy*yy))*(1 if c==0 else 1.45))).astype(np.int32)
def dct_encode(rgb,q,n,ans=False):
    h,w,_=rgb.shape;hh=math.ceil(h/n)*n;ww=math.ceil(w/n)*n
    y=np.pad(rgb_to_ycg(rgb),((0,hh-h),(0,ww-w),(0,0)),mode='edge')
    parts=[];out=np.empty_like(y)
    for c in range(3):
        block=y[...,c].reshape(hh//n,n,ww//n,n).transpose(0,2,1,3)
        step=dct_steps(q,c,n)
        coeff=np.rint(dctn(block,axes=(-2,-1),norm='ortho')/step).astype(np.int32)
        # Frequency-major layout exposes repeated zeroes and similar coefficients.
        v=coeff.transpose(2,3,0,1).reshape(n*n,-1)
        parts.append(packet(v,adaptive=True,ans=ans))
        out[...,c]=np.rint(idctn(coeff*step,axes=(-2,-1),norm='ortho')).transpose(0,2,1,3).reshape(hh,ww).astype(np.int32)
    return b''.join(parts),np.clip(ycg_to_rgb(out[:h,:w]),0,255).astype(np.uint8)
def dct_decode(body,pos,h,w,q,n):
    hh=math.ceil(h/n)*n;ww=math.ceil(w/n)*n;y=np.empty((hh,ww,3),np.int32)
    for c in range(3):
        v,pos=read_packet(body,pos,(n*n,hh//n*(ww//n)))
        coeff=v.reshape(n,n,hh//n,ww//n).transpose(2,3,0,1)
        y[...,c]=np.rint(idctn(coeff*dct_steps(q,c,n),axes=(-2,-1),norm='ortho')).transpose(0,2,1,3).reshape(hh,ww).astype(np.int32)
    return np.clip(ycg_to_rgb(y[:h,:w]),0,255).astype(np.uint8),pos

def spatial_encode(rgb,q,ans=False):
    y=rgb_to_ycg(rgb);parts=[];out=np.empty_like(y)
    for c in range(3):
        step=q if c==0 else (1 if q==1 else round(q*1.4))
        v=qround(y[...,c],step);parts.append(packet(v,ans=ans));out[...,c]=v*step
    return b''.join(parts),np.clip(ycg_to_rgb(out),0,255).astype(np.uint8)
def spatial_decode(body,pos,h,w,q):
    y=np.empty((h,w,3),np.int32)
    for c in range(3):
        v,pos=read_packet(body,pos,(h,w));y[...,c]=v*(q if c==0 else (1 if q==1 else round(q*1.4)))
    return np.clip(ycg_to_rgb(y),0,255).astype(np.uint8),pos

def palette_encode(rgb,q):
    # Exact palette of quantized RGB colors; no adaptive/learned color dictionary.
    a=np.clip(qround(rgb.astype(np.int32),q)*q,0,255).astype(np.uint8)
    colors,inv=np.unique(a.reshape(-1,3),axis=0,return_inverse=True)
    if len(colors)>256:return None
    p=struct.pack('<H',len(colors))+colors.tobytes()+packet(inv.reshape(a.shape[:2]).astype(np.int32))
    return p,a
def palette_decode(body,pos,h,w,q):
    n=struct.unpack_from('<H',body,pos)[0];pos+=2
    if not 1<=n<=256:raise ValueError('bad palette')
    colors=np.frombuffer(body[pos:pos+3*n],np.uint8).reshape(n,3);pos+=3*n
    idx,pos=read_packet(body,pos,(h,w))
    if idx.min()<0 or idx.max()>=n:raise ValueError('bad palette index')
    return colors[idx],pos
def correction(original,recon,bound,mask=None):
    e=original.astype(np.int32)-recon.astype(np.int32)
    r=np.sign(e)*np.maximum(np.abs(e)-bound,0)
    if mask is not None:r*=mask[...,None]
    return r
MODES={0:'wavelet',1:'spatial',2:'palette',3:'dct8',4:'dct16',5:'wavelet_plain',6:'wavelet_noctx',7:'wavelet_ans',8:'dct8_ans',9:'dct16_ans',10:'spatial_ans',11:'wavelet_ans_noctx'}

def encode(x,q=8,mode='auto',levels=4,bound=None,mask=None,rd_lambda=None):
    if not isinstance(x,np.ndarray) or x.dtype!=np.uint8 or x.ndim!=3 or x.shape[2] not in (3,4):raise ValueError('expected RGB/RGBA uint8')
    h,w,c=x.shape
    if h*w>MAX_PIXELS or min(h,w)<1 or not(1<=q<=255) or not(0<=levels<=8):raise ValueError('invalid parameters')
    if mask is not None and (mask.shape!=(h,w) or bound is None):raise ValueError('bad mask')
    if bound is not None and not 0<=bound<=255:raise ValueError('bad bound')
    rgb=x[...,:3];candidates=[]
    methods=[0,1,2,3,4,7,8,9,10] if mode=='auto' else [k for k,v in MODES.items() if v==mode]
    if not methods:raise ValueError('unknown mode')
    alpha=packet(x[...,3].astype(np.int32)) if c==4 else b''
    for m in methods:
        if m in (3,4,8,9) and q==1:continue
        if m in (0,5,6,7,11):b,y=wav_encode(rgb,q,levels,m!=5,m not in (6,11),m in (7,11))
        elif m in (1,10):b,y=spatial_encode(rgb,q,m==10)
        elif m==2:
            res=palette_encode(rgb,q)
            if res is None:continue
            b,y=res
        else:b,y=dct_encode(rgb,q,8 if m in (3,8) else 16,m in (8,9))
        # Optional residual side stream with exact pointwise maximum-error guarantee.
        if bound is None: tail=b'\x00';yy=y
        else:
            r=correction(rgb,y,bound,mask)
            tail=b'\x01'+b''.join(packet(r[...,i]) for i in range(3))
            yy=np.clip(y.astype(np.int32)+r,0,255).astype(np.uint8)
        body=b+alpha+tail
        out=HEADER.pack(b'AMC1',w,h,c,m,q,levels,len(body),zlib.crc32(body))+body
        mse=float(np.mean((rgb.astype(np.float32)-yy.astype(np.float32))**2))
        # Rate/distortion selection, default rate+MSE normalization or supplied lambda.
        lam=(0.055/(q*q)) if rd_lambda is None else rd_lambda
        score=8*len(out)/(h*w)+lam*mse
        candidates.append((score,out,y,mse))
    if not candidates:raise ValueError('no valid mode')
    return min(candidates,key=lambda x:x[0])[1]

def decode(blob):
    magic,w,h,c,m,q,L,n,crc=HEADER.unpack_from(blob)
    if magic!=b'AMC1' or not 1<=w*h<=MAX_PIXELS or c not in (3,4) or m not in MODES or not 1<=q<=255 or L>8 or n!=len(blob)-HEADER.size:raise ValueError('bad AMC header')
    body=blob[HEADER.size:]
    if zlib.crc32(body)!=crc:raise ValueError('CRC mismatch')
    if m in (0,5,6,7,11):y,pos=wav_decode(body,0,h,w,q,L)
    elif m in (1,10):y,pos=spatial_decode(body,0,h,w,q)
    elif m==2:y,pos=palette_decode(body,0,h,w,q)
    else:y,pos=dct_decode(body,0,h,w,q,8 if m in (3,8) else 16)
    if c==4:
        a,pos=read_packet(body,pos,(h,w))
        if a.min()<0 or a.max()>255:raise ValueError('bad alpha')
    flag=body[pos];pos+=1
    if flag==1:
        rs=[]
        for _ in range(3):
            r,pos=read_packet(body,pos,(h,w));rs.append(r)
        y=np.clip(y.astype(np.int32)+np.stack(rs,-1),0,255).astype(np.uint8)
    elif flag!=0:raise ValueError('bad correction flag')
    if pos!=len(body):raise ValueError('trailing bytes')
    if c==4:y=np.concatenate((y,a.astype(np.uint8)[...,None]),axis=-1)
    return y

def info(blob):
    _,w,h,c,m,q,L,n,crc=HEADER.unpack_from(blob)
    return dict(width=w,height=h,channels=c,mode=MODES[m],q=q,levels=L,bytes=len(blob))

def main():
    p=argparse.ArgumentParser();sp=p.add_subparsers(dest='cmd',required=True)
    e=sp.add_parser('encode');e.add_argument('input');e.add_argument('output');e.add_argument('--q',type=int,default=8);e.add_argument('--mode',default='auto',choices=['auto',*MODES.values()]);e.add_argument('--bound',type=int);e.add_argument('--mask')
    d=sp.add_parser('decode');d.add_argument('input');d.add_argument('output')
    i=sp.add_parser('info');i.add_argument('input')
    a=p.parse_args()
    if a.cmd=='encode':
        im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if im.has_transparency_data else 'RGB'))
        mask=None if not a.mask else np.asarray(Image.open(a.mask).convert('L'))>0
        b=encode(x,a.q,a.mode,bound=a.bound,mask=mask);Path(a.output).write_bytes(b);print(info(b))
    elif a.cmd=='decode':Image.fromarray(decode(Path(a.input).read_bytes())).save(a.output)
    else:print(info(Path(a.input).read_bytes()))
if __name__=='__main__':main()
