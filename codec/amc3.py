"""AMC3 experimental orthonormal/overlapped and sparse spectral image codec.
No AVIF or other image bitstream inside AMC3. AMC1 decoder compatibility.
"""
import argparse, functools, math, struct, zlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.fft import dctn, idctn
from numpy.lib.stride_tricks import sliding_window_view
import amc as old

HEADER=struct.Struct('<4sIIBBBBI I') # magic,w,h,c,mode,q,flags,body length,CRC
PACKLEN=struct.Struct('<I')
C=np.array([[1/np.sqrt(3),1/np.sqrt(3),1/np.sqrt(3)],
            [1/np.sqrt(2),0,-1/np.sqrt(2)],
            [1/np.sqrt(6),-2/np.sqrt(6),1/np.sqrt(6)]],dtype=np.float64)
MODES={
0:('surface',0,False,False,True),
1:('dct8_444',8,False,False,False),
2:('dct16_444',16,False,False,False),
3:('dct16_420',16,False,True,False),
4:('lapped8_444',8,True,False,False),
5:('lapped16_444',16,True,False,False),
6:('lapped16_420',16,True,True,False),
7:('surface_lapped16_444',16,True,False,True),
8:('surface_lapped16_420',16,True,True,True),
9:('dct32_444',32,False,False,False),
10:('lapped32_444',32,True,False,False),
11:('lapped8_420',8,True,True,False),
12:('poly_spatial',0,False,False,False),
13:('poly_lapped8',8,True,False,False),
}
NAMES={v[0]:k for k,v in MODES.items()}
TILES={'tile128':128,'tile256':256}

def color(x):
 return (x.astype(np.float64)-128)@C.T
def uncolor(x):
 return np.clip(np.rint(x@C+128),0,255).astype(np.uint8)
def down420(x):
 h,w=x.shape;a=np.pad(x,((0,h%2),(0,w%2)),mode='edge')
 return a.reshape(a.shape[0]//2,2,a.shape[1]//2,2).mean((1,3))
def up420(x,h,w):
 def axis(a,n,dim):
  # Each chroma sample is centered at luma coordinate 2i+0.5.
  t=(np.arange(n)-.5)/2;i=np.floor(t).astype(int);r=t-i
  j=np.clip(i,0,a.shape[dim]-1);k=np.clip(i+1,0,a.shape[dim]-1)
  if dim==0:return a[j,:]*(1-r[:,None])+a[k,:]*r[:,None]
  return a[:,j]*(1-r)+a[:,k]*r
 return axis(axis(x,h,0),w,1)
@functools.lru_cache(maxsize=8)
def mdct_matrix(n):
 t=np.arange(2*n,dtype=np.float64)[:,None];k=np.arange(n,dtype=np.float64)[None,:]
 win=np.sin(np.pi*(t+.5)/(2*n))
 return np.sqrt(2/n)*win*np.cos((np.pi/n)*(t+.5+n/2)*(k+.5))
def shape_for(h,w,n,lap):
 return ((h+n-1)//n+int(lap),(w+n-1)//n+int(lap),n,n)
def analysis(x,n,lap):
 h,w=x.shape;hh=math.ceil(h/n)*n;ww=math.ceil(w/n)*n
 z=np.pad(x,((0,hh-h),(0,ww-w)),mode='edge')
 if not lap:return dctn(z.reshape(hh//n,n,ww//n,n).transpose(0,2,1,3),axes=(-2,-1),norm='ortho')
 z=np.pad(z,((n,n),(n,n)),mode='edge')
 win=sliding_window_view(z,(2*n,2*n))[::n,::n]
 m=mdct_matrix(n)
 return m.T@win@m
def synthesis(a,h,w,n,lap):
 hh=math.ceil(h/n)*n;ww=math.ceil(w/n)*n
 if not lap:return idctn(a,axes=(-2,-1),norm='ortho').transpose(0,2,1,3).reshape(hh,ww)[:h,:w]
 m=mdct_matrix(n);v=m@a@m.T;bh,bw=a.shape[:2];out=np.zeros(((bh+1)*n,(bw+1)*n),np.float64)
 for i in range(2):
  for j in range(2):
   out[i*n:(i+bh)*n,j*n:(j+bw)*n]+=v[...,i*n:(i+1)*n,j*n:(j+1)*n].transpose(0,2,1,3).reshape(bh*n,bw*n)
 return out[n:n+h,n:n+w]

@functools.lru_cache(maxsize=8)
def groups(n):
 # DC is a spatial block grid; remaining frequency groups grow radially.
 y,x=np.indices((n,n));r=y+x
 bounds=[1,2,4,7,11,17,25,37,65]
 out=[];a=1
 for b in bounds[1:]:
  yy,xx=np.where((r>=a)&(r<b))
  if len(yy):out.append((yy,xx))
  a=b
 return out

def steps(q,c,n,sub,lap,profile):
 yy,xx=np.indices((n,n));r=np.hypot(yy,xx)/n
 # Quantizer in orthonormal color/transform coordinates. DCT DC strongly protected.
 s=q*(.48+.95*r+.45*r*r)*(1 if c==0 else (.78 if sub else 1.18))
 if lap:s=q*(.66+.70*r+.38*r*r)*(1 if c==0 else (.78 if sub else 1.18))
 if profile==1:s*=1+.40*r # high frequencies coarser
 if not lap:s[0,0]*=.7
 return np.maximum(.5,s)
# A2 triangular lattice normalized to unit fundamental cell area.
LATTICE_SCALE=np.sqrt(2/np.sqrt(3))
A2=np.array([[1,.5],[0,np.sqrt(3)/2]],dtype=np.float64)*LATTICE_SCALE
A2I=np.linalg.inv(A2)
def lattice_encode(z):
 # Pairs of adjacent spatial blocks at the same frequency; odd tail is scalar.
 a=z.transpose(2,3,0,1).reshape(z.shape[2],z.shape[3],-1)
 b=np.rint(a).astype(np.int32);p=(a.shape[-1]//2)*2
 if p:
  x=a[...,:p].reshape(*a.shape[:2],-1,2);base=np.rint(x@A2I.T).astype(np.int32)
  best=np.full(x.shape[:-1],np.inf);idx=base.copy()
  for i in (-1,0,1):
   for j in (-1,0,1):
    k=base+np.array([i,j],np.int32);d=np.sum((x-k@A2.T)**2,axis=-1)
    good=d<best;best=np.where(good,d,best);idx=np.where(good[...,None],k,idx)
  b[...,:p]=idx.reshape(*a.shape[:2],p)
 return b.reshape(z.shape[2],z.shape[3],*z.shape[:2]).transpose(2,3,0,1)
def lattice_decode(k):
 a=k.transpose(2,3,0,1).reshape(k.shape[2],k.shape[3],-1)
 b=a.astype(np.float64).copy();p=(a.shape[-1]//2)*2
 if p:b[...,:p]=(a[...,:p].reshape(*a.shape[:2],-1,2)@A2.T).reshape(*a.shape[:2],p)
 return b.reshape(k.shape[2],k.shape[3],*k.shape[:2]).transpose(2,3,0,1)
def dequantize(k,s,profile):
 return (lattice_decode(k) if profile==2 else k)*s
def quantize(a,s,profile):
 z=a/s
 if profile==2:return lattice_encode(z)
 k=np.rint(z).astype(np.int32)
 if profile!=1:return k
 # RD pruning: nearest level / next lower magnitude / zero, empirical histogram.
 # A normalized squared-error objective + tau * code length, per frequency group.
 out=k.copy();n=a.shape[-1]
 for ys,xs in groups(n):
  zz=z[...,ys,xs].ravel();kk=k[...,ys,xs].ravel()
  mag=np.abs(kk);m=int(mag.max(initial=0))
  cnt=np.bincount(mag,minlength=m+1).astype(np.float64)+.5
  cost=-np.log2(cnt/cnt.sum())+(np.arange(len(cnt))>0)
  signs=np.sign(kk);sm=np.maximum(mag-1,0)
  opts=np.stack([kk,signs*sm,np.zeros_like(kk)],axis=0)
  scores=(zz[None,:]-opts)**2+.10*cost[np.abs(opts)]
  res=opts[np.argmin(scores,axis=0),np.arange(len(kk))]
  out[...,ys,xs]=res.reshape(k[...,ys,xs].shape)
 return out
def _len(b):return PACKLEN.pack(len(b))+b
def _take(blob,p):
 n=PACKLEN.unpack_from(blob,p)[0];p+=4
 if n>len(blob)-p:raise ValueError('truncated packet')
 return blob[p:p+n],p+n
def _oldpkt(a,ans=True):
 return old.packet(np.ascontiguousarray(a,np.int32),adaptive=True,ans=ans)
def _readold(b,shape):
 x,p=old.read_packet(b,0,shape)
 if p!=len(b):raise ValueError('unexpected trailing coefficient data')
 return x
def bandpack(a,mode='auto'):
 a=np.ascontiguousarray(a,np.int32);v=a.ravel();nz=v!=0
 if not nz.any():return b'\x00'
 # Type 1 original entropy competition; type 2 occupancy + magnitude/sign symbols;
 # Type 3 index gaps + nonzero values; type 4 mixed second spatial differences.
 candidates=[b'\x01'+_len(_oldpkt(a))]
 if mode!='plain' and nz.sum()<v.size*.97:
  z=old.ZC.compress(np.packbits(nz,bitorder='little').tobytes())
  nzv=v[nz].reshape(1,-1)
  data=_oldpkt(nzv)
  candidates.append(b'\x02'+_len(z)+_len(data))
  ind=np.flatnonzero(nz).astype(np.int32);g=np.diff(ind,prepend=-1).reshape(1,-1).astype(np.int32)
  candidates.append(b'\x03'+struct.pack('<I',len(ind))+_len(_oldpkt(g))+_len(data))
 if mode!='plain' and a.shape[0]>1 and a.shape[1]>1:
  d=np.diff(np.diff(a,axis=1,prepend=0),axis=0,prepend=0)
  candidates.append(b'\x04'+_len(_oldpkt(d)))
 return min(candidates,key=len)
def bandread(blob,p,shape):
 tag=blob[p];p+=1;n=int(np.prod(shape))
 if tag==0:return np.zeros(shape,np.int32),p
 if tag in (1,4):
  b,p=_take(blob,p);v=_readold(b,shape)
  if tag==4:v=np.cumsum(np.cumsum(v,axis=0,dtype=np.int32),axis=1,dtype=np.int32)
  return v,p
 if tag==2:
  bits,p=_take(blob,p);raw=old.ZD.decompress(bits,max_output_size=(n+7)//8)
  if len(raw)!=(n+7)//8:raise ValueError('mask length')
  mask=np.unpackbits(np.frombuffer(raw,np.uint8),count=n,bitorder='little').astype(bool)
  k=int(mask.sum());ind=np.flatnonzero(mask)
 elif tag==3:
  k=struct.unpack_from('<I',blob,p)[0];p+=4
  if not 0<k<=n:raise ValueError('sparse count')
  b,p=_take(blob,p);g=_readold(b,(1,k)).ravel()
  if (g<1).any():raise ValueError('gap')
  ind=np.cumsum(g,dtype=np.int64)-1
  if ind[-1]>=n:raise ValueError('sparse index')
 else:raise ValueError('invalid band tag')
 b,p=_take(blob,p);v=_readold(b,(1,k)).ravel();x=np.zeros(n,np.int32);x[ind]=v
 return x.reshape(shape),p

def encode_coeff(k,plain=False):
 bh,bw,n,_=k.shape;out=[bandpack(k[...,0,0],mode='plain' if plain else 'auto')]
 for yy,xx in groups(n):
  v=k[...,yy,xx].reshape(bh*bw,len(yy)).T
  out.append(bandpack(v,mode='plain' if plain else 'auto'))
 return b''.join(out)
def decode_coeff(b,p,shape):
 bh,bw,n,_=shape;k=np.zeros(shape,np.int32)
 k[...,0,0],p=bandread(b,p,(bh,bw))
 for yy,xx in groups(n):
  v,p=bandread(b,p,(len(yy),bh*bw));k[...,yy,xx]=v.T.reshape(bh,bw,len(yy))
 return k,p
def surface_q(q,h,w):
 # Normalize full-plane coefficient size by sqrt(pixel count): RMS units.
 return max(.0625,q/40)*math.sqrt(h*w)
def surface_encode(x,q):
 h,w=x.shape;kh,kw=min(24,h),min(24,w);s=surface_q(q,h,w)
 cf=dctn(x,norm='ortho');k=np.rint(cf[:kh,:kw]/s).astype(np.int32)
 base=np.zeros((h,w),np.float64);base[:kh,:kw]=k*s
 return bandpack(k),idctn(base,norm='ortho')
def surface_decode(blob,p,h,w,q):
 kh,kw=min(24,h),min(24,w)
 k,p=bandread(blob,p,(kh,kw));a=np.zeros((h,w),np.float64);a[:kh,:kw]=k*surface_q(q,h,w)
 return idctn(a,norm='ortho'),p
def plane_encode(x,c,q,n,lap,sub,surface,profile,plain):
 h,w=x.shape;parts=[]
 if surface:
  z,base=surface_encode(x,q);parts.append(z)
 else:base=0
 if n:
  y=x-base;s=steps(q,c,n,sub,lap,profile);a=analysis(y,n,lap);k=quantize(a,s,profile)
  parts.append(encode_coeff(k,plain));base=base+synthesis(dequantize(k,s,profile),h,w,n,lap)
 return b''.join(parts),base
def plane_decode(blob,p,h,w,c,q,n,lap,sub,surface,profile):
 if surface:base,p=surface_decode(blob,p,h,w,q)
 else:base=0
 if n:
  k,p=decode_coeff(blob,p,shape_for(h,w,n,lap))
  base=base+synthesis(dequantize(k,steps(q,c,n,sub,lap,profile),profile),h,w,n,lap)
 return base,p
POLY_TERMS=[(i,j) for i in range(5) for j in range(5-i)]
POLY_STEP=.125
def poly_axes(h,w):
 y=np.linspace(-1,1,h) if h>1 else np.zeros(1)
 x=np.linspace(-1,1,w) if w>1 else np.zeros(1)
 return np.polynomial.legendre.legvander(y,4),np.polynomial.legendre.legvander(x,4)
def poly_synth(k,h,w):
 Y,X=poly_axes(h,w);B=np.zeros((5,5),np.float64)
 for a,(i,j) in zip(k,POLY_TERMS):B[i,j]=a*POLY_STEP
 return Y@B@X.T
def poly_fit(x):
 h,w=x.shape;Y,X=poly_axes(h,w);stride=max(1,int(np.sqrt(h*w/4096)))
 ys=np.arange(0,h,stride);xs=np.arange(0,w,stride)
 if h-1 not in ys:ys=np.append(ys,h-1)
 if w-1 not in xs:xs=np.append(xs,w-1)
 A=np.stack([(Y[ys,i,None]*X[xs,j]).ravel() for i,j in POLY_TERMS],-1)
 z=x[np.ix_(ys,xs)].ravel();coef=np.linalg.lstsq(A,z,rcond=None)[0]
 # Iteratively reweighted Cauchy loss, robust against local foreground.
 for _ in range(7):
  e=z-A@coef;sig=max(1.,1.4826*np.median(np.abs(e-np.median(e))))
  weight=1/(1+(e/(2.2*sig))**2);r=np.sqrt(weight)
  coef=np.linalg.lstsq(A*r[:,None],z*r,rcond=None)[0]
 k=np.clip(np.rint(coef/POLY_STEP),-32767,32767).astype(np.int32)
 return k,poly_synth(k,h,w)
def poly_encode_plane(x,c,q,n,profile,plain):
 h,w=x.shape;k,base=poly_fit(x);parts=[bandpack(k.reshape(1,-1))]
 if n:
  s=steps(q,c,n,False,True,profile);z=quantize(analysis(x-base,n,True),s,profile)
  parts.append(encode_coeff(z,plain));y=base+synthesis(dequantize(z,s,profile),h,w,n,True)
 else:
  step=max(.5,q*(.65 if c==0 else .82));z=np.rint((x-base)/step).astype(np.int32)
  parts.append(bandpack(z,mode='plain' if plain else 'auto'));y=base+z*step
 return b''.join(parts),y
def poly_decode_plane(blob,p,h,w,c,q,n,profile):
 k,p=bandread(blob,p,(1,len(POLY_TERMS)));base=poly_synth(k.ravel(),h,w)
 if n:
  z,p=decode_coeff(blob,p,shape_for(h,w,n,True));s=steps(q,c,n,False,True,profile)
  return base+synthesis(dequantize(z,s,profile),h,w,n,True),p
 z,p=bandread(blob,p,(h,w));step=max(.5,q*(.65 if c==0 else .82))
 return base+z*step,p
def encode(x,q=8,mode='lapped16_444',profile=1,plain=False,bound=None,mask=None):
 if mode in TILES:return tile_encode(x,q,TILES[mode],profile,bound,mask)
 if x.dtype!=np.uint8 or x.ndim!=3 or x.shape[-1] not in (3,4):raise ValueError('RGB(A) uint8 required')
 h,w,c=x.shape
 if not 1<=h*w<=old.MAX_PIXELS or not 1<=q<=255 or profile not in (0,1,2) or mode not in NAMES:raise ValueError('parameters')
 if bound is not None and not 0<=bound<=255:raise ValueError('bad bound')
 if mask is not None and (mask.shape!=(h,w) or bound is None):raise ValueError('mask')
 m=NAMES[mode];_,n,lap,sub,surface=MODES[m];y=color(x[...,:3]);parts=[];recs=[]
 for i in range(3):
  plane=down420(y[...,i]) if sub and i else y[...,i]
  b,r=poly_encode_plane(plane,i,q,n,profile,plain) if m in (12,13) else plane_encode(plane,i,q,n,lap,sub,surface,profile,plain);parts.append(b)
  recs.append(up420(r,h,w) if sub and i else r)
 z=uncolor(np.stack(recs,-1))
 if c==4:parts.append(bandpack(x[...,3].astype(np.int32)))
 if bound is None:parts.append(b'\x00')
 else:
  r=old.correction(x[...,:3],z,bound,mask);parts.append(b'\x01');parts.extend(bandpack(r[...,i]) for i in range(3))
 body=b''.join(parts)
 return HEADER.pack(b'AMC3',w,h,c,m,q,profile,len(body),zlib.crc32(body))+body
def decode(b):
 if b[:4]==b'AMC1':return old.decode(b)
 if b[:4]==b'AMCT':return tile_decode(b)
 magic,w,h,c,m,q,pf,nbytes,crc=HEADER.unpack_from(b)
 if magic!=b'AMC3' or min(w,h)<1 or w*h>old.MAX_PIXELS or c not in (3,4) or m not in MODES or not 1<=q<=255 or pf not in (0,1,2) or nbytes!=len(b)-HEADER.size:raise ValueError('header')
 blob=b[HEADER.size:]
 if zlib.crc32(blob)!=crc:raise ValueError('CRC')
 _,n,lap,sub,surface=MODES[m];p=0;recs=[]
 for i in range(3):
  hh,ww=((h+1)//2,(w+1)//2) if sub and i else (h,w)
  a,p=poly_decode_plane(blob,p,hh,ww,i,q,n,pf) if m in (12,13) else plane_decode(blob,p,hh,ww,i,q,n,lap,sub,surface,pf)
  recs.append(up420(a,h,w) if sub and i else a)
 z=uncolor(np.stack(recs,-1))
 if c==4:a,p=bandread(blob,p,(h,w))
 flag=blob[p];p+=1
 if flag==1:
  r=[]
  for i in range(3):v,p=bandread(blob,p,(h,w));r.append(v)
  z=np.clip(z.astype(np.int32)+np.stack(r,-1),0,255).astype(np.uint8)
 elif flag!=0:raise ValueError('correction flag')
 if p!=len(blob):raise ValueError('trailing bytes')
 if c==4:
  if a.min()<0 or a.max()>255:raise ValueError('alpha')
  z=np.concatenate((z,a.astype(np.uint8)[...,None]),-1)
 return z
def tile_encode(x,q=8,tile=256,profile=1,bound=None,mask=None):
 if x.ndim!=3 or x.dtype!=np.uint8 or x.shape[-1] not in (3,4) or tile not in (128,256):raise ValueError('tile params')
 h,w,c=x.shape
 if not 1<=h*w<=old.MAX_PIXELS or not 1<=q<=255 or profile not in (0,1,2):raise ValueError('tile params')
 if bound is not None and not 0<=bound<=255:raise ValueError('bound')
 if mask is not None and (mask.shape!=(h,w) or bound is None):raise ValueError('mask')
 out=[];lam=8/(q*q)
 for yy in range(0,h,tile):
  for xx in range(0,w,tile):
   r=x[yy:yy+tile,xx:xx+tile];rm=None if mask is None else mask[yy:yy+tile,xx:xx+tile]
   # Each tile tests a low-dimensional smooth surface and two different texture transforms.
   # All child headers and length prefixes are counted. No generator or external codec.
   candidates=[]
   for m in ('surface','lapped8_444','dct16_420'):
    b=encode(r,q,m,profile,bound=bound,mask=rm);z=decode(b)
    e=r.astype(np.float64)-z.astype(np.float64);score=8*(len(b)+4)+lam*np.sum(e*e)/r.shape[2]
    candidates.append((score,b))
   # Old pure integer wavelet baseline can compete; exact mode can also beat expensive correction.
   b=old.encode(r,q,'wavelet_ans',bound=bound,mask=rm);z=old.decode(b)
   e=r.astype(np.float64)-z.astype(np.float64);candidates.append((8*(len(b)+4)+lam*np.sum(e*e)/r.shape[2],b))
   if bound is not None:
    b=old.encode(r,1,'spatial_ans');candidates.append((8*(len(b)+4),b))
   out.append(_len(min(candidates,key=lambda a:a[0])[1]))
 body=b''.join(out)
 return HEADER.pack(b'AMCT',w,h,c,0 if tile==128 else 1,q,profile,len(body),zlib.crc32(body))+body
def tile_decode(b):
 magic,w,h,c,m,q,pf,nb,crc=HEADER.unpack_from(b)
 if magic!=b'AMCT' or min(w,h)<1 or w*h>old.MAX_PIXELS or c not in (3,4) or m not in (0,1) or not 1<=q<=255 or pf not in (0,1,2) or nb!=len(b)-HEADER.size:raise ValueError('tile header')
 body=b[HEADER.size:]
 if zlib.crc32(body)!=crc:raise ValueError('tile CRC')
 t=128 if m==0 else 256;out=np.empty((h,w,c),np.uint8);p=0
 for y in range(0,h,t):
  for x in range(0,w,t):
   z,p=_take(body,p)
   if z[:4] not in (b'AMC1',b'AMC3'):raise ValueError('nested or unsupported tile')
   # Validate dimensions before child allocation.
   _,tw,th,tc,*_=HEADER.unpack_from(z)
   if (th,tw,tc)!=(min(t,h-y),min(t,w-x),c):raise ValueError('tile dimensions')
   out[y:y+t,x:x+t]=decode(z)
 if p!=len(body):raise ValueError('trailing tile bytes')
 return out

def cli():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
 e=sub.add_parser('encode');e.add_argument('input');e.add_argument('output');e.add_argument('--q',type=int,default=8);e.add_argument('--mode',choices=[*NAMES,*TILES],default='lapped16_444');e.add_argument('--profile',type=int,choices=[0,1,2],default=1);e.add_argument('--bound',type=int);e.add_argument('--mask')
 d=sub.add_parser('decode');d.add_argument('input');d.add_argument('output')
 a=p.parse_args()
 if a.cmd=='encode':
  im=Image.open(a.input);x=np.array(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'));mask=np.asarray(Image.open(a.mask).convert('L'))>0 if a.mask else None
  b=encode(x,a.q,a.mode,a.profile,bound=a.bound,mask=mask);Path(a.output).write_bytes(b);print(len(b),'bytes')
 else:Image.fromarray(decode(Path(a.input).read_bytes())).save(a.output)
if __name__=='__main__':cli()
