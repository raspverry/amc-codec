"""Native context arithmetic codec. Build: cc -O3 -shared -fPIC context.c -o context_native.so"""
import ctypes as C
from pathlib import Path
import numpy as np
P=C.c_void_p
lib=C.CDLL(str(Path(__file__).resolve().parent/'context_native.so'))
lib.ctx_encode.argtypes=[P,P,P,C.c_int,C.c_int,C.c_int,P,C.c_size_t];lib.ctx_encode.restype=C.c_int64
lib.ctx_decode.argtypes=[P,C.c_size_t,P,P,C.c_int,C.c_int,C.c_int,P];lib.ctx_decode.restype=C.c_int
def ptr(a):return a.ctypes.data if a is not None else None
def args(x,groups,parent):
 x=np.ascontiguousarray(x,dtype=np.int32)
 if x.ndim!=3:raise ValueError('expected coefficient planes')
 g=np.ascontiguousarray(groups,dtype=np.uint8)
 if g.shape!=(x.shape[0],) or (g>7).any():raise ValueError('group')
 p=None if parent is None else np.ascontiguousarray(parent,dtype=np.int32)
 if p is not None and p.shape!=x.shape:raise ValueError('parent')
 return x,g,p
def encode(x,groups,parent=None):
 x,g,p=args(x,groups,parent);b=np.zeros(x.size*8+64,np.uint8)
 n=lib.ctx_encode(ptr(x),ptr(p),ptr(g),*x.shape,ptr(b),len(b))
 if n<0:raise ValueError(f'encode error {n}')
 return b[:n].tobytes()
def decode(b,shape,groups,parent=None):
 x,g,p=args(np.empty(shape,np.int32),groups,parent);a=np.frombuffer(b,np.uint8)
 n=lib.ctx_decode(ptr(a),len(a),ptr(p),ptr(g),*x.shape,ptr(x))
 if n:raise ValueError(f'decode error {n}')
 return x
