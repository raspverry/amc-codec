"""AMC9: trained nonlinear predictive lifting with transmitted model and closed-loop details.

All inference in the learned predictor and the Haar lifting pair is integer.
The lowpass codec is AMC5; its existing floating-point transforms are unchanged.
No external image-format payloads or generative reconstruction claims.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import struct
import zlib
import numpy as np
import zstandard as zs
from PIL import Image
import amc as a1
import amc5
import amc8

HEAD = struct.Struct('<4sIIBBBBIIIII')
# magic,w,h,channels,mode,base q,detail q,base bytes,model bytes,detail bytes,alpha bytes,CRC
DIM, HIDDEN, OUT, SCALE = 24, 24, 9, 1024
SHAPES = ((DIM,HIDDEN),(HIDDEN,),(HIDDEN,OUT),(OUT,))
MODEL_SIZE = 2*sum(int(np.prod(s)) for s in SHAPES)
MODES = ('zero','analytic','learned')
GROUPS = [0,1,2]*3
DIRS = ((0,-1),(0,1),(-1,0),(1,0),(-1,-1),(-1,1),(1,-1),(1,1))


def lift(x):
    """Exact integer 2x2 separable Haar lifting; edge pad odd dimensions."""
    h,w = x.shape[:2]
    x = np.pad(x.astype(np.int32),((0,h%2),(0,w%2),(0,0)),mode='edge')
    a,b,c,d = x[::2,::2],x[::2,1::2],x[1::2,::2],x[1::2,1::2]
    u,t = b-a,d-c
    l,k = a+(u>>1),c+(t>>1)
    V,D = k-l,t-u
    L,H = l+(V>>1),u+(D>>1)
    return L,np.stack((H,V,D),axis=2)


def unlift(L,f,h,w,clip=True):
    H,V,D = [f[:,:,i].astype(np.int32) for i in range(3)]
    L = L.astype(np.int32)
    l,u = L-(V>>1),H-(D>>1)
    k,t = l+V,u+D
    a,c = l-(u>>1),k-(t>>1)
    z = np.empty((2*L.shape[0],2*L.shape[1],3),np.int32)
    z[::2,::2],z[::2,1::2],z[1::2,::2],z[1::2,1::2] = a,a+u,c,c+t
    z=z[:h,:w]
    return np.clip(z,0,255).astype(np.uint8) if clip else z


def shift(x,dy,dx):
    return x[np.ix_(np.clip(np.arange(x.shape[0])+dy,0,x.shape[0]-1),
                    np.clip(np.arange(x.shape[1])+dx,0,x.shape[1]-1))]


def features(L):
    L = L.astype(np.int32)
    return np.concatenate([shift(L,dy,dx)-L for dy,dx in DIRS],axis=-1)


def rdiv(x,s):
    # Signed nearest integer, ties away from zero.
    return np.sign(x)*((np.abs(x)+s//2)//s)


def analytic(L):
    L=L.astype(np.int32)
    H=rdiv(shift(L,0,1)-shift(L,0,-1),4)
    V=rdiv(shift(L,1,0)-shift(L,-1,0),4)
    D=rdiv(shift(L,1,1)-shift(L,1,-1)-shift(L,-1,1)+shift(L,-1,-1),16)
    return np.stack((H,V,D),axis=2).astype(np.int32)


def serialize_model(weights):
    if tuple(a.shape for a in weights)!=SHAPES:
        raise ValueError('model shape')
    raw=b''.join(np.asarray(a,dtype='<i2').tobytes() for a in weights)
    return zs.ZstdCompressor(level=9).compress(raw)


def deserialize_model(b):
    if zs.frame_content_size(b)!=MODEL_SIZE:
        raise ValueError('model size')
    raw=zs.ZstdDecompressor().decompress(b,max_output_size=MODEL_SIZE)
    if len(raw)!=MODEL_SIZE:raise ValueError('model length')
    out=[];p=0
    for shape in SHAPES:
        n=2*int(np.prod(shape))
        out.append(np.frombuffer(raw[p:p+n],'<i2').reshape(shape).astype(np.int64))
        p+=n
    return out


def load_model(path):
    path=Path(path)
    if path.suffix=='.json':
        d=json.loads(path.read_text())
        b=base64.b64decode(d['model_base64'],validate=True)
        if hashlib.sha256(b).hexdigest()!=d['model_sha256']:
            raise ValueError('model SHA-256')
    else:
        b=path.read_bytes()
    deserialize_model(b)
    return b


def predict(L,mode,model=None):
    if mode=='zero':return np.zeros((*L.shape[:2],3,3),np.int32)
    base=analytic(L)
    if mode=='analytic':return base
    if mode!='learned' or model is None:raise ValueError('predictor')
    W,b,Z,c=model
    # X=f/64, h=ReLU(XW+b), correction=64(hZ+c).
    # W,b,Z,c represented in Q10. Integer products use int64.
    f=features(L).reshape(-1,DIM).astype(np.int64)
    hidden=np.maximum(rdiv(f@W+64*b,64),0)
    correction=rdiv(64*(hidden@Z+SCALE*c),SCALE*SCALE)
    correction=np.clip(correction,-128,128).reshape(base.shape).astype(np.int32)
    return np.clip(base+correction,-510,510).astype(np.int32)


def encode_base(x,q):
    L,details=lift(x[...,:3])
    b=amc5.encode(L.astype(np.uint8),q,'wave_mix')
    return b,amc5.decode(b),details


def color_detail(d):
    return np.stack([a1.rgb_to_ycg(d[:,:,i]) for i in range(3)],axis=2)


def uncolor_detail(d):
    return np.stack([a1.ycg_to_rgb(d[:,:,i]) for i in range(3)],axis=2)


def quantize(detail,pred,q):
    d=color_detail(detail-pred)
    steps=np.array([q,q,1 if q==1 else 2*q],np.int32).reshape(1,1,3,1)
    k=rdiv(d,steps).astype(np.int32)
    return k.reshape(*k.shape[:2],9).transpose(2,0,1)


def restore(k,pred,q):
    steps=np.array([q,q,1 if q==1 else 2*q],np.int32).reshape(1,1,3,1)
    h,w=k.shape[1:]
    d=k.transpose(1,2,0).reshape(h,w,3,3)*steps
    return pred+uncolor_detail(d)


def context(L,q):
    # Decoded coarse-scale magnitude proxy; no source-derived side map.
    p=np.abs(color_detail(analytic(L)))
    s=np.maximum(1,q)
    return (p.reshape(*p.shape[:2],9).transpose(2,0,1)//s).astype(np.int32)


def detail_packet(k,L,q):
    par=context(L,q)
    a=b'\x00'+amc5.pack(k,GROUPS,par,predict=True)
    # Apply reversible 5/3 to the integer symbols, never re-quantize.
    k2=np.stack([a1.wave(z,2) for z in k])
    b=b'\x01'+amc5.pack(k2,GROUPS,predict=True)
    v=k.astype('<i2')  # symbol range bounded by RGB lifting and prediction
    if not np.array_equal(v.astype(np.int32),k):raise ValueError('symbol range')
    c=b'\x02'+amc8.pack_z(v)
    return min((a,b,c),key=len)


def read_detail(b,L,q):
    if not b:raise ValueError('empty detail')
    shape=(9,*L.shape[:2])
    tag=b[0]
    if tag==2:return amc8.unpack_z(b[1:],shape,'<i2').astype(np.int32)
    if tag not in (0,1):raise ValueError('detail tag')
    k,p=amc5.unpack(b,1,shape,GROUPS,context(L,q) if tag==0 else None)
    if p!=len(b):raise ValueError('detail trailing')
    if tag==1:k=np.stack([a1.wave(z,2,inverse=True) for z in k])
    return k


def assemble(x,base,mode,bq,q,model_bytes,detail):
    h,w,c=x.shape
    alpha=amc8.pack_z(x[...,3]) if c==4 else b''
    model_bytes=model_bytes if mode=='learned' else b''
    body=base+model_bytes+detail+alpha
    return HEAD.pack(b'AMC9',w,h,c,MODES.index(mode),bq,q,len(base),len(model_bytes),len(detail),len(alpha),zlib.crc32(body))+body


def encode(x,mode='learned',base_q=4,q=5,model_bytes=None):
    if x.ndim!=3 or x.shape[2] not in (3,4) or x.dtype!=np.uint8 or not 1<=x.shape[0]*x.shape[1]<=a1.MAX_PIXELS:
        raise ValueError('RGB(A) uint8 dimensions')
    if mode not in MODES or not 1<=base_q<=255 or not 1<=q<=255:raise ValueError('params')
    if mode=='learned' and model_bytes is None:raise ValueError('model required')
    b,L,d=encode_base(x,base_q)
    model=deserialize_model(model_bytes) if mode=='learned' else None
    p=predict(L,mode,model)
    k=quantize(d,p,q)
    return assemble(x,b,mode,base_q,q,model_bytes,detail_packet(k,L,q))


def decode(b):
    if len(b)<HEAD.size:raise ValueError('short header')
    magic,w,h,c,m,bq,q,nb,nm,nd,na,crc=HEAD.unpack_from(b)
    if magic!=b'AMC9' or not 1<=w*h<=a1.MAX_PIXELS or c not in (3,4) or m>=len(MODES) or min(bq,q,nb,nd)<1:
        raise ValueError('header')
    if (m==2)!=(nm>0) or (c==4)!=(na>0):raise ValueError('model/alpha length')
    body=b[HEAD.size:]
    if len(body)!=nb+nm+nd+na or zlib.crc32(body)!=crc:raise ValueError('length or CRC')
    base=body[:nb]
    if len(base)<amc5.HEAD.size or base[:4]!=b'AMC5':raise ValueError('base format')
    _,bw,bh,bc,_,actual_bq,*_=amc5.HEAD.unpack_from(base)
    if (bh,bw,bc)!=((h+1)//2,(w+1)//2,3) or actual_bq!=bq:raise ValueError('base dimensions/quantizer')
    L=amc5.decode(base)
    model=deserialize_model(body[nb:nb+nm]) if m==2 else None
    pred=predict(L,MODES[m],model)
    k=read_detail(body[nb+nm:nb+nm+nd],L,q)
    y=unlift(L,restore(k,pred,q),h,w)
    if c==4:
        y=np.concatenate((y,amc8.unpack_z(body[-na:],(h,w,1),'u1')),-1)
    return y


def cli():
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='op',required=True)
    e=s.add_parser('encode')
    d=s.add_parser('decode')
    for sub in (e,d):
        sub.add_argument('input',type=Path);sub.add_argument('output',type=Path)
    e.add_argument('--mode',choices=MODES,default='learned')
    e.add_argument('--base-q',type=int,default=4);e.add_argument('--q',type=int,default=5)
    e.add_argument('--model',type=Path)
    a=p.parse_args()
    if a.op=='encode':
        im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'))
        mb=load_model(a.model) if a.model else None
        if a.mode=='learned' and mb is None:p.error('--model is required in learned mode')
        a.output.write_bytes(encode(x,a.mode,a.base_q,a.q,mb))
    else:Image.fromarray(decode(a.input.read_bytes())).save(a.output)


if __name__=='__main__':cli()
