"""AP14: joint ternary support/sign and nonzero-magnitude coding.

Exact re-encoding of AR12 integer subbands. Each 2x2 pattern is a symbol
in a ternary 81-symbol alphabet. Magnitudes are coded only at occupied
positions; actual adaptive packet alternatives compete with legacy modes.
No trained model is required by the decoder.
"""
import argparse,zlib
from pathlib import Path
import numpy as np
from PIL import Image
import amc as a1,amc3 as a3,amc4 as a4,amc5 as a5,amc8,amc10 as a10,amc12_rd as ar,ctx12,rans

HEAD=ar.HEAD
RADIX=np.array([1,3,9,27],np.int32)

def split(k):
    c,h,w=k.shape
    pad=np.pad(k,((0,0),(0,h%2),(0,w%2)),mode='constant')
    return pad.reshape(c,(h+1)//2,2,(w+1)//2,2).transpose(0,1,3,2,4).reshape(c,(h+1)//2,(w+1)//2,4)

def merge(k,h,w):
    c,bh,bw,_=k.shape
    return k.reshape(c,bh,bw,2,2).transpose(0,1,3,2,4).reshape(c,bh*2,bw*2)[:,:h,:w]

def signs(a):
    return np.sum(np.where(a>0,1,np.where(a<0,2,0))*RADIX,axis=-1).astype(np.uint8)

def from_sign(u):
    digit=(u[...,None].astype(np.int32)//RADIX)%3
    return np.where(digit==1,1,np.where(digit==2,-1,0)).astype(np.int32)

def parent_class(parent,sh):
    if parent is None:return np.zeros(sh,np.int32)
    p=np.max(abs(split(parent)),axis=-1)
    return np.where(p>=7,3,np.where(p>=3,2,np.where(p>=1,1,0))).astype(np.int32)

def group_rans(a,classes,nclasses):
    out=[]
    for i in range(nclasses):
        z=rans.enc(a[classes==i].astype(np.uint32))
        if z is None:return None
        out.append(a3._len(z))
    return b''.join(out)

def read_groups(b,classes,nclasses):
    out=np.empty(classes.shape,np.uint32);p=0
    for i in range(nclasses):
        z,p=a3._take(b,p);sel=classes==i
        out[sel]=rans.dec(z,int(np.sum(sel)))
    if p!=len(b):raise ValueError('AP14 grouped rANS trailing')
    return out

def support_pack(u,p,o):
    c,h,w=u.shape
    opts=[b'\x00'+amc8.pack_z(u)]
    a=rans.enc(u.ravel())
    if a is not None:opts.append(b'\x01'+a)
    z=group_rans(u,np.broadcast_to(np.arange(c)[:,None,None],u.shape),c)
    if z is not None:opts.append(b'\x02'+z)
    if p is not None:
        classes=4*np.broadcast_to(np.arange(c)[:,None,None],u.shape)+parent_class(p,u.shape)
        z=group_rans(u,classes,4*c)
        if z is not None:opts.append(b'\x03'+z)
    # Native integer packet uses previously reconstructed spatial signs.
    par=None if p is None else signs(split(p)).astype(np.int32)
    z=ctx12.best(u.astype(np.int32),[o]*c,par,mosaic=False)
    if z is not None:opts.append(b'\x04'+z)
    return min(opts,key=len)

def support_read(z,sh,p,o):
    t=z[0];c,h,w=sh;n=c*h*w
    if t==0:a=amc8.unpack_z(z[1:],sh,'u1')
    elif t==1:a=rans.dec(z[1:],n).reshape(sh)
    elif t==2:a=read_groups(z[1:],np.broadcast_to(np.arange(c)[:,None,None],sh),c)
    elif t==3:
        if p is None:raise ValueError('AP14 missing parent')
        classes=4*np.broadcast_to(np.arange(c)[:,None,None],sh)+parent_class(p,sh)
        a=read_groups(z[1:],classes,4*c)
    elif t==4:
        par=None if p is None else signs(split(p)).astype(np.int32);a=ctx12.decode(z[1:],sh,[o]*c,par)
    else:raise ValueError('AP14 support mode')
    if np.min(a,initial=0)<0 or np.max(a,initial=0)>=81:raise ValueError('AP14 symbol range')
    return a

def magnitude_pack(v,mask,o):
    a=(np.abs(v[mask])-1).astype(np.uint32)
    if not len(a):return b''
    if np.max(a)>32767:raise ValueError('AP14 magnitude range')
    opts=[b'\x00'+amc8.pack_z(a.astype('<u2'))]
    z=rans.enc(a)
    if z is not None:opts.append(b'\x01'+z)
    cls=np.broadcast_to(np.arange(v.shape[0])[:,None,None,None],v.shape)[mask]
    z=group_rans(a,cls,v.shape[0])
    if z is not None:opts.append(b'\x02'+z)
    # Magnitudes conditioned by channel and lane in the 2x2 vector.
    cls=(np.broadcast_to(4*np.arange(v.shape[0])[:,None,None,None],v.shape)+np.arange(4))[mask]
    z=group_rans(a,cls,4*v.shape[0])
    if z is not None:opts.append(b'\x03'+z)
    opts.append(b'\x04'+a5.pack(a.reshape(1,1,-1).astype(np.int32),[o],predict=True))
    return min(opts,key=len)

def magnitude_read(z,mask,o):
    n=int(np.sum(mask));c=mask.shape[0]
    if not n:
        if z:raise ValueError('AP14 magnitude nonempty')
        return np.empty(0,np.int32)
    if not z:raise ValueError('AP14 missing magnitudes')
    t=z[0]
    if t==0:a=amc8.unpack_z(z[1:],(n,),'<u2')
    elif t==1:a=rans.dec(z[1:],n)
    elif t in (2,3):
        cls=np.broadcast_to(np.arange(c)[:,None,None,None],mask.shape) if t==2 else np.broadcast_to(4*np.arange(c)[:,None,None,None],mask.shape)+np.arange(4)
        a=read_groups(z[1:],cls[mask],c if t==2 else 4*c)
    elif t==4:
        a,p=a5.unpack(z,1,(1,1,n),[o]);a=a.ravel()
        if p!=len(z):raise ValueError('AP14 magnitude trailing')
    else:raise ValueError('AP14 magnitude mode')
    if np.min(a,initial=0)<0 or np.max(a,initial=0)>32767:raise ValueError('AP14 magnitude range')
    return a.astype(np.int32)+1

def pack(k,o,parent=None):
    k=np.asarray(k,np.int32);a=split(k);u=signs(a);mask=a!=0
    return a3._len(support_pack(u,parent,o))+a3._len(magnitude_pack(a,mask,o))

def unpack(b,shape,o,parent=None):
    c,h,w=shape;p=0;u,p=a3._take(b,p);z,p=a3._take(b,p)
    if p!=len(b):raise ValueError('AP14 pattern trailing')
    sign=from_sign(support_read(u,(c,(h+1)//2,(w+1)//2),parent,o));mask=sign!=0
    m=magnitude_read(z,mask,o);a=np.zeros_like(sign);a[mask]=m*sign[mask]
    return merge(a,h,w)

def walk(b,rec=False,stats=None):
    magic,w,h,c,m,q,lev,nb,crc=HEAD.unpack_from(b);body=b[HEAD.size:]
    if magic not in (b'AR12',b'AP14') or not 1<=w*h<=a1.MAX_PIXELS or c not in (3,4) or m or q or lev!=4 or nb!=len(body) or zlib.crc32(body)!=crc:raise ValueError('AP14 header')
    parents={};p=0;parts=[];out=np.zeros((h,w,3),np.float64);wins=0;trials=0
    for o,sy,sx,l in a1.bands(h,w,4):
        z,p=a3._take(body,p)
        if len(z)<3 or z[0] not in ar.STEPS or z[1]>=len(ar.RATIOS):raise ValueError('AP14 band')
        sh=out[sy,sx].shape[:2];par=ar.scaled_parent(parents.get(o),sh,z[0],z[1])
        if z[2]==8:k=unpack(z[3:],(3,*sh),o,par)
        else:k=ar.read_symbol(z[2:],(3,*sh),o,par)
        parents[o]=(k,z[0],z[1]);out[sy,sx]=k.transpose(1,2,0)*ar.quantstep(z[0],z[1])
        if rec and o and k.size>=48:
            candidate=z[:2]+b'\x08'+pack(k,o,par);trials+=1
            if len(candidate)<len(z):
                assert np.array_equal(unpack(candidate[3:],k.shape,o,par),k)
                z=candidate;wins+=1
        parts.append(a3._len(z))
    alpha=body[p:] if c==4 else b''
    if c!=4 and p!=len(body):raise ValueError('AP14 trailing')
    if rec:
        body=b''.join(parts)+alpha;res=HEAD.pack(b'AP14',w,h,c,m,q,lev,len(body),zlib.crc32(body))+body
        if stats is not None:stats.update(trials=trials,wins=wins,old_bytes=len(b),new_bytes=len(res))
        return res if len(res)<len(b) else b
    y=a10.synth(out)
    if c==4:y=np.concatenate((y,amc8.unpack_z(alpha,(h,w,1),'u1')),-1)
    return y

def recode(b,stats=None):return walk(b,True,stats)
def decode(b):return walk(b)

def main():
    p=argparse.ArgumentParser(description=__doc__);ss=p.add_subparsers(dest='op',required=True)
    for op in ('recode','decode'):
        a=ss.add_parser(op);a.add_argument('input',type=Path);a.add_argument('output',type=Path)
    a=p.parse_args()
    if a.op=='recode':a.output.write_bytes(recode(a.input.read_bytes()))
    else:Image.fromarray(decode(a.input.read_bytes())).save(a.output)
if __name__=='__main__':main()
