"""Static empirical 12-bit rANS, native acceleration optional; exact Python fallback."""
import ctypes as ct, struct
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
SCALE=4096;L=1<<23
try:
 lib=ct.CDLL(str(ROOT/'rans_native.so'))
 u32=np.ctypeslib.ndpointer(np.uint32,flags='C_CONTIGUOUS')
 u16=np.ctypeslib.ndpointer(np.uint16,flags='C_CONTIGUOUS')
 u8=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
 lib.amc_rans_encode.argtypes=[u32,ct.c_size_t,u16,u16,u8,ct.c_size_t];lib.amc_rans_encode.restype=ct.c_int64
 lib.amc_rans_decode.argtypes=[u8,ct.c_size_t,u32,ct.c_size_t,u16,u16,u16];lib.amc_rans_decode.restype=ct.c_int
except OSError:lib=None
def normalize(count):
 # Positive integer frequencies totaling 4096; largest-remainder style reallocation.
 raw=count.astype(float)*SCALE/count.sum();f=np.maximum(1,np.floor(raw).astype(np.int64))
 delta=SCALE-int(f.sum())
 if delta>0:
  order=np.argsort(-(raw-f),kind='stable')
  for k in range(delta):f[order[k%len(f)]]+=1
 elif delta<0:
  while delta<0:
   order=np.argsort(-(f-raw),kind='stable')
   for j in order:
    if f[j]>1:
     f[j]-=1;delta+=1
     if delta==0:break
 assert f.sum()==SCALE and f.min()>=1
 return f.astype(np.uint16)
def enc(u):
 n=len(u)
 if not n:return b''
 if int(u.max())>65535:return None
 counts=np.bincount(u.astype(np.int64));syms=np.flatnonzero(counts)
 if len(syms)>512:return None
 f=normalize(counts[syms]);cum=(np.cumsum(f,dtype=np.int64)-f).astype(np.uint16)
 mapping=np.zeros(len(counts),np.uint32);mapping[syms]=np.arange(len(syms),dtype=np.uint32)
 ids=np.ascontiguousarray(mapping[u],dtype=np.uint32)
 if lib is not None:
  out=np.empty(n*4+16,np.uint8);off=lib.amc_rans_encode(ids,n,f,cum,out,len(out))
  if off<0:raise RuntimeError('rans failed')
  bitstream=out[off:].tobytes()
 else:
  x=L;tail=bytearray()
  for j in ids[::-1]:
   ff,cc=int(f[j]),int(cum[j]);xmax=((L>>12)<<8)*ff
   while x>=xmax:tail.append(x&255);x>>=8
   x=((x//ff)<<12)+x%ff+cc
  bitstream=struct.pack('<I',x)+bytes(tail[::-1])
 tbl=np.stack((syms,f),axis=1).astype('<u2').tobytes()
 return struct.pack('<H',len(syms))+tbl+bitstream
def dec(blob,n):
 if not n:
  if blob:raise ValueError('bad empty group')
  return np.empty(0,np.uint32)
 if len(blob)<10:raise ValueError('bad rANS packet')
 k=struct.unpack_from('<H',blob)[0];end=2+4*k
 if not 1<=k<=512 or end+4>len(blob):raise ValueError('bad rANS table')
 t=np.frombuffer(blob[2:end],'<u2').reshape(k,2)
 sym=t[:,0].astype(np.uint32);f=np.ascontiguousarray(t[:,1],dtype=np.uint16)
 if not np.all(np.diff(sym.astype(np.int64))>0) or int(f.sum())!=4096 or f.min()==0:raise ValueError('bad rANS frequency')
 cum=(np.cumsum(f,dtype=np.int64)-f).astype(np.uint16)
 lut=np.repeat(np.arange(k,dtype=np.uint16),f)
 src=np.frombuffer(blob[end:],np.uint8);ids=np.empty(n,np.uint32)
 if lib is not None:
  if lib.amc_rans_decode(src,len(src),ids,n,f,cum,lut):raise ValueError('rANS state mismatch')
 else:
  x=struct.unpack_from('<I',blob,end)[0];pos=end+4
  for i in range(n):
   slot=x&4095;j=int(lut[slot]);ids[i]=j;x=int(f[j])*(x>>12)+slot-int(cum[j])
   while x<L:
    if pos>=len(blob):raise ValueError('rANS truncated')
    x=(x<<8)|blob[pos];pos+=1
  if pos!=len(blob) or x!=L:raise ValueError('rANS state mismatch')
 return sym[ids]
def enc_groups(u,sizes):
 out=[];p=0
 for n in sizes:
  b=enc(u[p:p+n]);p+=n
  if b is None:return None
  out.append(struct.pack('<I',len(b))+b)
 return b''.join(out)
def dec_groups(blob,sizes):
 out=[];p=0
 for n in sizes:
  l=struct.unpack_from('<I',blob,p)[0];p+=4
  if p+l>len(blob):raise ValueError('invalid group length')
  out.append(dec(blob[p:p+l],n));p+=l
 if p!=len(blob):raise ValueError('trailing rANS bytes')
 return np.concatenate(out)
