"""Native causal fixed-share context mixture. All numeric state is integral."""
from pathlib import Path
import ctypes as C
import numpy as np
from ctx import args,ptr
P=C.c_void_p
lib=C.CDLL(str(Path(__file__).resolve().parent/'context12_native.so'))
lib.ctx12_encode.argtypes=[P,P,P,P,C.c_int,C.c_int,C.c_int,C.c_int,P,C.c_size_t]
lib.ctx12_encode.restype=C.c_int64
lib.ctx12_decode.argtypes=[P,C.c_size_t,P,P,P,C.c_int,C.c_int,C.c_int,C.c_int,P]
lib.ctx12_decode.restype=C.c_int

def fit_slopes(x):
    """Q8 least squares, fit once per plane; coefficients transmitted."""
    slopes=np.zeros(x.shape[0],'<i2')
    for j in range(1,len(x)):
        a=x[j-1].ravel().astype(np.float64);b=x[j].ravel().astype(np.float64)
        den=np.dot(a,a)
        if den:slopes[j]=np.clip(np.rint(256*np.dot(a,b)/den),-1024,1024)
    return slopes

def encode(x,groups,parent=None,mode=0,slopes=None):
    x,g,p=args(x,groups,parent)
    if not 1<=len(x)<=128 or not x.size or np.max(np.abs(x.astype(np.int64)))>4194303:raise ValueError('symbol range')
    if mode not in range(5):raise ValueError('mode')
    if mode>=3:
        slopes=fit_slopes(x) if slopes is None else np.ascontiguousarray(slopes,dtype='<i2')
        if slopes.shape!=(len(x),):raise ValueError('slopes')
    else:slopes=None
    b=np.zeros(x.size*12+128,np.uint8)
    n=lib.ctx12_encode(ptr(x),ptr(p),ptr(g),ptr(slopes),*x.shape,mode,ptr(b),len(b))
    if n<=0:raise ValueError(f'ctx12 encode {n}')
    return bytes((mode,))+(slopes[1:].tobytes() if slopes is not None else b'')+b[:n].tobytes()

def decode(b,shape,groups,parent=None):
    if not b or b[0]>5 or not 1<=shape[0]<=128 or min(shape)<1:raise ValueError('ctx12 header')
    if b[0]==5:return mosaic_decode(b,shape,groups,parent)
    mode=b[0];offset=1;slopes=None
    if mode>=3:
        offset+=2*(shape[0]-1)
        if len(b)<=offset:raise ValueError('ctx12 slopes')
        slopes=np.r_[np.int16(0),np.frombuffer(b[1:offset],'<i2')].astype('<i2')
    x,g,p=args(np.empty(shape,np.int32),groups,parent);a=np.frombuffer(b[offset:],np.uint8)
    n=lib.ctx12_decode(ptr(a),len(a),ptr(p),ptr(g),ptr(slopes),*shape,mode,ptr(x))
    if n:raise ValueError(f'ctx12 decode {n}')
    return x

def best(x,groups,parent=None,predict=True,cross=True,stats=None,mosaic=True):
    if x.size<48 or not x.any():return None
    modes=[0,2]+([1] if predict else [])
    if cross and x.shape[0]>1:modes += [3,4] if predict else [3]
    slopes=fit_slopes(x) if cross and x.shape[0]>1 else None
    opts=[encode(x,groups,parent,m,slopes) for m in modes]
    if mosaic:
        for tile in (64,128):
            if x.shape[1]*x.shape[2]>=tile*tile*2 and max(x.shape[1:])>tile:
                opts.append(mosaic_encode(x,groups,parent,tile,predict,cross));modes.append(5 if tile==64 else 6)
    result=min(opts,key=len)
    if stats is not None:stats.update(mode=result[0],sizes={m:len(z) for m,z in zip(modes,opts)})
    return result


def varint(n):
    n=int(n)
    if n<0:raise ValueError('varint')
    out=bytearray()
    while n>=128:out.append(128|(n&127));n>>=7
    out.append(n);return bytes(out)


def readvar(b,p):
    n=0
    for shift in range(0,35,7):
        if p>=len(b):raise ValueError('short varint')
        c=b[p];p+=1;n|=(c&127)<<shift
        if c<128:return n,p
    raise ValueError('overlong varint')


def mosaic_encode(x,groups,parent,tile,predict=True,cross=True):
    """Region-wise competition with explicit mode/length costs.

    Every tile is independent: the previously coded parent and channel are
    available locally, but no neighboring tile state is assumed.
    """
    import amc5
    if tile not in (64,128):raise ValueError('tile size')
    parts=[bytes((5,0 if tile==64 else 1))]
    for y in range(0,x.shape[1],tile):
        for z in range(0,x.shape[2],tile):
            k=x[:,y:y+tile,z:z+tile];par=None if parent is None else parent[:,y:y+tile,z:z+tile]
            if not k.any():parts.append(b'\x00');continue
            if np.all(k==k[:,:1,:1]):
                zz=k[:,0,0].astype(np.int64)
                parts.append(b'\x03'+b''.join(varint(2*abs(int(v))-(v>0)) for v in zz));continue
            opts=[b'\x01'+amc5.pack(k,groups,par,predict=predict)]
            v=best(k,groups,par,predict,cross,mosaic=False)
            if v is not None:opts.append(b'\x02'+varint(len(v))+v)
            parts.append(min(opts,key=len))
    return b''.join(parts)


def mosaic_decode(b,shape,groups,parent):
    import amc5
    if len(b)<2 or b[1] not in (0,1):raise ValueError('mosaic header')
    tile=64 if b[1]==0 else 128;p=2;x=np.zeros(shape,np.int32)
    for y in range(0,shape[1],tile):
        for z in range(0,shape[2],tile):
            sh=x[:,y:y+tile,z:z+tile].shape;par=None if parent is None else parent[:,y:y+tile,z:z+tile]
            if p>=len(b):raise ValueError('mosaic tile')
            tag=b[p];p+=1
            if tag==0:continue
            if tag==1:k,p=amc5.unpack(b,p,sh,groups,par)
            elif tag==2:
                n,p=readvar(b,p)
                if n<1 or p+n>len(b) or b[p]>=5:raise ValueError('mosaic length')
                k=decode(b[p:p+n],sh,groups,par);p+=n
            elif tag==3:
                vals=[]
                for _ in range(sh[0]):
                    u,p=readvar(b,p)
                    if u>8388606:raise ValueError('constant range')
                    vals.append((u+1)//2 if u&1 else -(u//2))
                k=np.array(vals,np.int32)[:,None,None]
            else:raise ValueError('mosaic tile tag')
            x[:,y:y+tile,z:z+tile]=k
    if p!=len(b):raise ValueError('mosaic trailing')
    return x
