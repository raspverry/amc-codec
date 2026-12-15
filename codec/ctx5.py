"""Integer hierarchical arithmetic coder, native reference implementation."""
import ctypes as C
from pathlib import Path
import numpy as np
from ctx import args,ptr
P=C.c_void_p
lib=C.CDLL(str(Path(__file__).resolve().parent/'context5_native.so'))
lib.ctx5_encode.argtypes=[P,P,P,C.c_int,C.c_int,C.c_int,C.c_int,P,C.c_size_t];lib.ctx5_encode.restype=C.c_int64
lib.ctx5_decode.argtypes=[P,C.c_size_t,P,P,C.c_int,C.c_int,C.c_int,C.c_int,P];lib.ctx5_decode.restype=C.c_int
def encode(x,groups,parent=None,mode=0):
 x,g,p=args(x,groups,parent);b=np.zeros(x.size*8+64,np.uint8)
 n=lib.ctx5_encode(ptr(x),ptr(p),ptr(g),*x.shape,mode,ptr(b),len(b))
 if n<0:raise ValueError(f'ctx5 encode {n}')
 return b[:n].tobytes()
def decode(b,shape,groups,parent=None,mode=0):
 x,g,p=args(np.empty(shape,np.int32),groups,parent);a=np.frombuffer(b,np.uint8)
 n=lib.ctx5_decode(ptr(a),len(a),ptr(p),ptr(g),*x.shape,mode,ptr(x))
 if n:raise ValueError(f'ctx5 decode {n}')
 return x
