import ctypes as C
from pathlib import Path
import numpy as np
P=C.c_void_p
lib=C.CDLL(str(Path(__file__).resolve().parent/'palette5_native.so'))
lib.pal5_encode.argtypes=[P,C.c_int,C.c_int,P,C.c_size_t];lib.pal5_encode.restype=C.c_int64
lib.pal5_decode.argtypes=[P,C.c_size_t,C.c_int,C.c_int,P];lib.pal5_decode.restype=C.c_int
def encode(x):
 x=np.ascontiguousarray(x,dtype=np.uint8);b=np.zeros(x.size*5+64,np.uint8)
 n=lib.pal5_encode(x.ctypes.data,*x.shape,b.ctypes.data,len(b))
 if n<0:raise ValueError('palette arithmetic encode')
 return b[:n].tobytes()
def decode(z,shape):
 b=np.frombuffer(z,np.uint8);v=np.empty(shape,np.uint8);n=lib.pal5_decode(b.ctypes.data,len(b),*shape,v.ctypes.data)
 if n:raise ValueError('palette arithmetic decode')
 return v
