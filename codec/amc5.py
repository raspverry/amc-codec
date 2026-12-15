"""AMC5 — hierarchical probability mixture, subband color decorrelation, sparse foreground coding.
Standalone reference format; no external image codestream. Legacy AMC1/3/4 compatibility.
"""
import argparse,struct,zlib,math
from pathlib import Path
import numpy as np
from PIL import Image
import zstandard as zs
import amc as a1,amc3 as a3,amc4 as a4,ctx5
HEAD=a3.HEADER
MODES=['wave_mix','wave_mix_420','wave_mix_pca','bandklt','bandklt_rd','poly_palette','poly_residual_palette','palette_mix','poly_mix','poly_mix_pca','wave_adapt','wave_adapt_420','bandklt_cross','dct_mix8','dct_mix16','lap_mix8','poly_palette_cat','poly_residual_palette_cat','palette_cat','wave_guide420','wave_guide420_pca']
# Tags: legacy complete packet (0), mixed probability coder with predictor 0..3 (1..4).
def pack(x,groups,parent=None,predict=False,plain=False):
 x=np.asarray(x,np.int32)
 old=a4.pack(x,groups,parent,plain=plain)
 if not x.any():return b'\x00'+old
 c=[b'\x00'+old]
 for m in ([0,3] if predict else [0]):
  c.append(bytes([m+1])+a3._len(ctx5.encode(x,groups,parent,m)))
 return min(c,key=len)
def unpack(b,p,shape,groups,parent=None):
 t=b[p];p+=1
 if t==0:return a4.unpack(b,p,shape,groups,parent)
 if 1<=t<=4:z,p=a3._take(b,p);return ctx5.decode(z,shape,groups,parent,t-1),p
 raise ValueError('mixed packet tag')
def laplace_quant(v,step,pf):
 # Local expected |z| estimates from source, used only to choose quantized coefficient.
 # Discretized zero-mean Laplace: P0=1-exp(-.5/b), Pm=.5(1-exp(-1/b))exp(-(m-.5)/b).
 from scipy.ndimage import uniform_filter
 z=v/step;b=np.maximum(.045,uniform_filter(abs(z),size=5,mode='nearest'))
 k=np.rint(z).astype(np.int32)
 opts=np.stack([k,np.sign(k)*np.maximum(np.abs(k)-1,0),np.zeros_like(k)])
 m=np.abs(opts)
 # Stable log of 1-exp(-a) via expm1.
 r0=-np.log2(-np.expm1(-.5/b));rm=(-np.log(.5*-np.expm1(-1/b))+(m-.5)/b)/np.log(2)
 rate=np.where(m==0,r0,rm)
 tau=.15 if pf==0 else .30
 c=(z[None]-opts)**2+tau*rate
 return np.take_along_axis(opts,np.argmin(c,axis=0)[None],axis=0)[0]
def wave_encode(plane,q,c,sub,pf,adapt=False):
 a=a4.wave(plane);h,w=a.shape;parents={};parts=[]
 for o,sy,sx,l in a1.bands(h,w,4):
  v=a[sy,sx];step=a4.wstep(q,c,o,l,sub,pf);pm=a4.parent_map(parents.get(o),v.shape)
  k=(laplace_quant(v,step,pf) if adapt else a4.wquant(v,step,pm,.17 if pf==0 else .34)) if o else np.rint(v/step).astype(np.int32)
  pr=None if pm is None else pm[None]
  if o==0:
   d=np.diff(np.diff(k,axis=1,prepend=0),axis=0,prepend=0)
   parts.append(min([b'\x00'+pack(k[None],[0],predict=True),b'\x01'+pack(d[None],[0],predict=True)],key=len))
  else:parts.append(pack(k[None],[o],pr,predict=adapt))
  parents[o]=k
 return b''.join(parts)
def wave_decode(b,p,h,w,q,c,sub,pf):
 a=np.zeros((h,w),np.float64);parents={}
 for o,sy,sx,l in a1.bands(h,w,4):
  shape=a[sy,sx].shape;pm=a4.parent_map(parents.get(o),shape);pr=None if pm is None else pm[None]
  if o==0:f=b[p];p+=1
  k,p=unpack(b,p,(1,*shape),[o],pr);k=k[0]
  if o==0:
   if f==1:k=np.cumsum(np.cumsum(k,axis=0,dtype=np.int32),axis=1,dtype=np.int32)
   elif f!=0:raise ValueError('LL')
  a[sy,sx]=k*a4.wstep(q,c,o,l,sub,pf);parents[o]=k
 return a4.wave(a,inverse=True),p
def band_step(q,c,o,l,pf):
 # Coefficient gain near 1 for interior 9/7 synthesis. Maintain magnitude-dependent protection.
 return a4.wstep(q,c,o,l,False,pf)
def basis(v,s):
 # Per-subband uncentered covariance. Q14 transmitted, inverse computed explicitly.
 flat=v.reshape(-1,3)
 z=flat[::max(1,len(flat)//40000)];cov=z.T@z/max(1,len(z))
 eig,C=np.linalg.eigh(cov);C=C[:,::-1].T
 for i in range(3):
  k=int(np.argmax(abs(C[i])));C[i]*=1 if C[i,k]>=0 else -1
 k=np.rint(C*16384).astype('<i2');m=k.astype(np.float64)/16384
 # Gaussian high-rate proxy, floored for low variance. Require savings exceeding matrix side information.
 old=np.diag(a3.C@cov@a3.C.T);new=np.diag(m@cov@m.T)
 gain=.5*len(flat)*np.sum(np.log2((1+old/s**2)/(1+new/s**2)))
 if gain>18*8+24:return m,b'\x01'+k.tobytes()
 return a3.C,b'\x00'
def readbasis(b,p):
 tag=b[p];p+=1
 if tag==0:return a3.C,p
 if tag!=1:raise ValueError('color transform flag')
 C=np.frombuffer(b[p:p+18],'<i2').reshape(3,3).astype(np.float64)/16384;p+=18
 if np.max(np.abs(C@C.T-np.eye(3)))>4e-4:raise ValueError('basis')
 return C,p
def shared_scale(k):
 return np.max(np.abs(k),axis=-1).astype(np.int32)
def band_encode(x,q,pf,rd=False,cross=False):
 h,w,_=x.shape;co=np.stack([a4.wave(x[...,c].astype(np.float64)-128) for c in range(3)],-1);parts=[];parents={}
 for o,sy,sx,l in a1.bands(h,w,4):
  v=co[sy,sx];C,b=basis(v,band_step(q,0,o,l,pf));parts.append(b)
  z=v@C.T;pm=a4.parent_map(parents.get(o),v.shape[:2]);ks=[]
  for c in range(3):
   step=band_step(q,c,o,l,pf)
   # Cross-channel scale enrichment uses only previously decoded coefficients, never original pixels.
   pr=(None if pm is None else pm.copy())
   if ks:
    last=np.max(np.abs(np.stack(ks,-1)),axis=-1)
    pr=last if pr is None else np.maximum(pr,last)
   k=(laplace_quant(z[...,c],step,pf) if cross else a4.wquant(z[...,c],step,pr,.16 if pf==0 else .31)) if rd and o else np.rint(z[...,c]/step).astype(np.int32)
   par=None if pr is None else pr[None];base=pack(k[None],[o],par,predict=o==0)
   if cross and c:
    prev=ks[0].astype(np.int64);den=float(np.sum(prev.astype(np.float64)**2));slope=int(np.clip(np.rint(256*np.sum(prev.astype(np.float64)*k)/max(den,1e-9)),-1024,1024))
    pred=((prev*slope+128)//256).astype(np.int32)
    cand=[b'\x00'+base]
    if slope:cand.append(b'\x01'+struct.pack('<h',slope)+pack((k-pred)[None],[o],par,predict=o==0))
    base=min(cand,key=len)
   parts.append(base);ks.append(k)
  parents[o]=shared_scale(np.stack(ks,-1))
 return b''.join(parts)
def band_decode(b,p,h,w,q,pf,cross=False):
 co=np.zeros((h,w,3),np.float64);parents={}
 for o,sy,sx,l in a1.bands(h,w,4):
  C,p=readbasis(b,p);shape=co[sy,sx].shape[:2];pm=a4.parent_map(parents.get(o),shape);ks=[]
  for c in range(3):
   pr=None if pm is None else pm.copy()
   if ks:
    last=np.max(np.abs(np.stack(ks,-1)),axis=-1);pr=last if pr is None else np.maximum(pr,last)
   slope=0
   if cross and c:
    tag=b[p];p+=1
    if tag==1:slope=struct.unpack_from('<h',b,p)[0];p+=2
    elif tag!=0:raise ValueError('cross predictor')
   k,p=unpack(b,p,(1,*shape),[o],None if pr is None else pr[None]);kk=k[0]
   if slope:kk=kk+((ks[0].astype(np.int64)*slope+128)//256).astype(np.int32)
   ks.append(kk)
  v=np.stack([k*band_step(q,c,o,l,pf) for c,k in enumerate(ks)],-1)
  co[sy,sx]=v@np.linalg.inv(C.T)
  parents[o]=shared_scale(np.stack(ks,-1))
 return np.clip(np.rint(np.stack([a4.wave(co[...,c],inverse=True) for c in range(3)],-1)+128),0,255).astype(np.uint8),p
# Efficient palette index packets include separate row-run representation as an actual byte candidate.
def indexpack(idx,cat=False):
 idx=np.asarray(idx,np.uint8);a=idx.astype(np.int32);zc=zs.ZstdCompressor(level=12);c=[]
 for tag,z in enumerate([a,np.diff(a,axis=1,prepend=0),np.diff(a,axis=0,prepend=0),np.diff(np.diff(a,axis=1,prepend=0),axis=0,prepend=0)]):
  c.append(bytes([tag])+zc.compress(z.astype(np.uint8).tobytes()))
 # RLE in raster flatten, with boundaries encoded in uint32 lengths; lossless.
 v=idx.ravel();k=np.flatnonzero(np.r_[True,v[1:]!=v[:-1]]);runs=np.diff(k,append=len(v)).astype('<u4')
 r=struct.pack('<I',len(k))+v[k].tobytes()+runs.tobytes()
 c.append(b'\x04'+zc.compress(r));c.append(b'\x05'+pack(a[None],[0],predict=True))
 if cat:
  import palctx
  c.append(b'\x06'+palctx.encode(idx))
 return a3._len(min(c,key=len))
def indexread(b,p,shape):
 z,p=a3._take(b,p);tag=z[0];n=math.prod(shape);zd=zs.ZstdDecompressor()
 if tag<4:
  raw=zd.decompress(z[1:],max_output_size=n)
  if len(raw)!=n:raise ValueError('index size')
  a=np.frombuffer(raw,np.uint8).reshape(shape).astype(np.int32)
  if tag in (1,3):a=np.cumsum(a,axis=1,dtype=np.int32)
  if tag in (2,3):a=np.cumsum(a,axis=0,dtype=np.int32)
  a&=255
 elif tag==4:
  raw=zd.decompress(z[1:],max_output_size=4+5*n);nr=struct.unpack_from('<I',raw)[0]
  if not 1<=nr<=n or len(raw)!=4+5*nr:raise ValueError('runs')
  v=np.frombuffer(raw[4:4+nr],np.uint8);ln=np.frombuffer(raw[4+nr:],'<u4')
  if np.sum(ln,dtype=np.int64)!=n or np.any(ln==0):raise ValueError('run length')
  a=np.repeat(v,ln).reshape(shape)
 elif tag==6:
  import palctx
  a=palctx.decode(z[1:],shape)
 elif tag==5:
  a,t=unpack(z,1,(1,*shape),[0])
  if t!=len(z):raise ValueError('index trailing')
  a=a[0]
 else:raise ValueError('index tag')
 if a.min()<0 or a.max()>255:raise ValueError('index range')
 return a.astype(np.uint8),p
def quant_palette(pixels,n,pf):
 # Sampled palette optimized using Pillow median cut or octree. Remap all pixels by exact nearest centroid.
 if len(pixels)==0:return np.empty((0,3),np.uint8),np.empty(0,np.uint8)
 p=np.asarray(pixels,np.uint8)
 # Fit from all selected pixels as a single-row image; limit fitting sample for large images.
 maxfit=200000;fit=p[::max(1,(len(p)+maxfit-1)//maxfit)]
 im=Image.fromarray(fit.reshape(1,-1,3)).quantize(colors=max(2,min(n,255)),method=Image.Quantize.MEDIANCUT if pf==0 else Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE)
 used=np.unique(np.asarray(im));cl=np.asarray(im.getpalette(),np.uint8).reshape(-1,3)[used]
 cl=cl[np.argsort(cl.astype(np.float64)@[.2126,.7152,.0722],kind='stable')]
 # nearest palette point, squared RGB error; iterative kmeans refinement once, no model outside stream.
 from scipy.spatial import cKDTree
 tr=cKDTree(cl.astype(np.float64));_,ix=tr.query(p,workers=1)
 if len(cl)>1:
  cnt=np.bincount(ix,minlength=len(cl));means=np.stack([np.bincount(ix,weights=p[:,c],minlength=len(cl)) for c in range(3)],-1)
  cl=np.where((cnt>0)[:,None],np.rint(means/np.maximum(1,cnt[:,None])),cl).astype(np.uint8)
  _,ix=cKDTree(cl.astype(np.float64)).query(p,workers=1)
 return cl,ix.astype(np.uint8)
def polybase(x):
 ks=[];bases=[]
 for c in range(3):
  k,base=a3.poly_fit(x[...,c].astype(np.float64)-128);ks.append(k);bases.append(base+128)
 return np.stack(ks),np.stack(bases,-1)
def fg_encode(x,q,pf,residual=False,cat=False):
 k,base=polybase(x);e=x[...,:3].astype(np.float64)-base
 t=max(1.,q*.43);mask=np.max(abs(e),axis=-1)>t;idx=np.zeros(mask.shape,np.uint8)
 n=max(4,min(254,int(440/q+2)))
 if residual:colors=np.clip(np.rint((e[mask]+255)/2),0,255).astype(np.uint8)
 else:colors=x[...,:3][mask]
 cl,j=quant_palette(colors,n,pf);idx[mask]=j+1
 parts=[pack(k[:,None,:],[0,0,0],predict=True,plain=True),struct.pack('<H',len(cl)),cl.tobytes(),indexpack(idx,cat)]
 return b''.join(parts)
def fg_decode(b,p,h,w,residual=False):
 k,p=unpack(b,p,(3,1,len(a3.POLY_TERMS)),[0,0,0]);base=np.stack([a3.poly_synth(k[i,0],h,w)+128 for i in range(3)],-1)
 n=struct.unpack_from('<H',b,p)[0];p+=2
 if n>254:raise ValueError('foreground palette count')
 cl=np.frombuffer(b[p:p+3*n],np.uint8).reshape(n,3);p+=3*n;idx,p=indexread(b,p,(h,w))
 if idx.max()>n:raise ValueError('foreground palette index')
 mask=idx>0
 if residual:base[mask]+=cl[(idx[mask]-1).astype(int)].astype(np.float64)*2-255
 else:base[mask]=cl[(idx[mask]-1).astype(int)]
 return np.clip(np.rint(base),0,255).astype(np.uint8),p
def palette_encode(x,q,pf,cat=False):
 h,w=x.shape[:2];cl,idx=quant_palette(x[...,:3].reshape(-1,3),max(2,q),pf)
 return struct.pack('<H',len(cl))+cl.tobytes()+indexpack(idx.reshape(h,w),cat)
def palette_decode(b,p,h,w):
 n=struct.unpack_from('<H',b,p)[0];p+=2
 if not 1<=n<=255:raise ValueError('palette n')
 cl=np.frombuffer(b[p:p+3*n],np.uint8).reshape(n,3);p+=3*n;idx,p=indexread(b,p,(h,w))
 if idx.max()>=n:raise ValueError('palette idx')
 return cl[idx],p
def poly_mix_encode(x,q,pf,pca=False):
 C=a4.matrix(x) if pca else a3.C;y=(x[...,:3].astype(np.float64)-128)@C.astype(np.float64).T;parts=[C.tobytes()] if pca else []
 for c in range(3):
  k,base=a3.poly_fit(y[...,c]);step=max(.5,q*(.65 if c==0 else .82)*(1 if pf==0 else .8));v=np.rint((y[...,c]-base)/step).astype(np.int32)
  parts.append(pack(k.reshape(1,1,-1),[0],predict=True));parts.append(pack(v[None],[0],predict=True))
 return b''.join(parts)
def poly_mix_decode(b,p,h,w,q,pf,pca=False):
 C=np.frombuffer(b[p:p+36],'<f4').reshape(3,3).astype(np.float64) if pca else a3.C;p+=36 if pca else 0
 if pca and (not np.isfinite(C).all() or np.max(np.abs(C@C.T-np.eye(3)))>1e-5):raise ValueError('PCA')
 y=[]
 for c in range(3):
  k,p=unpack(b,p,(1,1,len(a3.POLY_TERMS)),[0]);v,p=unpack(b,p,(1,h,w),[0]);step=max(.5,q*(.65 if c==0 else .82)*(1 if pf==0 else .8))
  y.append(a3.poly_synth(k.ravel(),h,w)+v[0]*step)
 return np.clip(np.rint(np.stack(y,-1)@C+128),0,255).astype(np.uint8),p
def dct_mix_encode(x,q,pf,n,lap):
 y=(x[...,:3].astype(np.float64)-128)@a3.C.T;parts=[]
 for c in range(3):
  a=a3.analysis(y[...,c],n,lap);step=a4.qstep(q,c,n,False,lap,pf);k=a3.quantize(a,step,1 if pf==0 else 0)
  bh,bw,_,_=k.shape;v=k.transpose(2,3,0,1).reshape(n*n,bh,bw);dc=v[:1];dif=np.diff(np.diff(dc,axis=1,prepend=0),axis=2,prepend=0)
  dcpart=min([b'\x00'+pack(dc,[0],predict=True),b'\x01'+pack(dif,[0],predict=True)],key=len)
  new=b'\x01'+dcpart+pack(v[1:],a4.freq_groups(n)[1:],plain=True)
  old=b'\x00'+a4.coeff_pack(k)
  parts.append(a3._len(min([old,new],key=len)))
 return b''.join(parts)
def dct_mix_decode(b,p,h,w,q,pf,n,lap):
 out=[];shape=a3.shape_for(h,w,n,lap);bh,bw,_,_=shape
 for c in range(3):
  z,p=a3._take(b,p)
  if z[0]==0:k,t=a4.coeff_unpack(z,1,shape)
  elif z[0]==1:
   dc,t=unpack(z,2,(1,bh,bw),[0])
   if z[1]==1:dc=np.cumsum(np.cumsum(dc,axis=1,dtype=np.int32),axis=2,dtype=np.int32)
   elif z[1]!=0:raise ValueError('DC flag')
   ac,t=unpack(z,t,(n*n-1,bh,bw),a4.freq_groups(n)[1:])
   k=np.concatenate((dc,ac)).reshape(n,n,bh,bw).transpose(2,3,0,1)
  else:raise ValueError('DCT tag')
  if t!=len(z):raise ValueError('DCT trailing')
  out.append(a3.synthesis(k*a4.qstep(q,c,n,False,lap,pf),h,w,n,lap))
 return np.clip(np.rint(np.stack(out,-1)@a3.C+128),0,255).astype(np.uint8),p
def guide420(chroma,luma,h,w,pf):
 # Local linear regression in decoded low-resolution planes only, high-frequency luma detail injection.
 from scipy.ndimage import uniform_filter
 small=a3.down420(luma);r=3 if pf==0 else 5
 mu=uniform_filter(small,size=r,mode='nearest');mv=uniform_filter(chroma,size=r,mode='nearest')
 cov=uniform_filter(small*chroma,size=r,mode='nearest')-mu*mv
 var=np.maximum(0,uniform_filter(small*small,size=r,mode='nearest')-mu*mu)
 slope=np.clip(cov/(var+(12. if pf==0 else 30.)),-1.5,1.5)
 # Confidence regularization; never infer content outside decoded luminance.
 slope=uniform_filter(slope,size=3,mode='nearest')
 detail=luma-a3.up420(small,h,w)
 return a3.up420(chroma,h,w)+a3.up420(slope,h,w)*detail
def encode(x,q=12,mode='bandklt_rd',profile=0):
 if x.dtype!=np.uint8 or x.ndim!=3 or x.shape[-1] not in (3,4):raise ValueError('RGB(A) uint8')
 h,w,c=x.shape
 if not 1<=h*w<=a1.MAX_PIXELS or not 1<=q<=255 or profile not in (0,1) or mode not in MODES:raise ValueError('parameters')
 if mode.startswith(('wave_mix','wave_adapt','wave_guide')):
  pca=mode in ('wave_mix_pca','wave_guide420_pca');sub=mode.endswith('_420') or mode.startswith('wave_guide');C=a4.matrix(x) if pca else a3.C
  y=(x[...,:3].astype(np.float64)-128)@C.astype(np.float64).T;parts=[C.tobytes()] if pca else []
  for i in range(3):parts.append(wave_encode(a3.down420(y[...,i]) if sub and i else y[...,i],q,i,sub,profile,mode.startswith('wave_adapt')))
  body=b''.join(parts)
 elif mode.startswith('bandklt'):body=band_encode(x[...,:3],q,profile,mode in ('bandklt_rd','bandklt_cross'),mode=='bandklt_cross')
 elif mode in ('dct_mix8','dct_mix16','lap_mix8'):body=dct_mix_encode(x,q,profile,16 if mode=='dct_mix16' else 8,mode=='lap_mix8')
 elif mode.startswith('poly_mix'):body=poly_mix_encode(x,q,profile,mode.endswith('_pca'))
 elif mode in ('palette_mix','palette_cat'):body=palette_encode(x,q,profile,mode=='palette_cat')
 else:body=fg_encode(x,q,profile,mode.startswith('poly_residual'),mode.endswith('_cat'))
 if c==4:body+=pack(x[...,3][None].astype(np.int32),[0],predict=True)
 return HEAD.pack(b'AMC5',w,h,c,MODES.index(mode),q,profile,len(body),zlib.crc32(body))+body
def decode(b):
 if b[:4]!=b'AMC5':return a4.decode(b)
 magic,w,h,c,m,q,pf,nb,crc=HEAD.unpack_from(b)
 if min(w,h)<1 or w*h>a1.MAX_PIXELS or c not in (3,4) or m>=len(MODES) or not 1<=q<=255 or pf not in (0,1) or nb!=len(b)-HEAD.size:raise ValueError('header')
 z=b[HEAD.size:];p=0
 if zlib.crc32(z)!=crc:raise ValueError('CRC')
 mode=MODES[m]
 if mode.startswith(('wave_mix','wave_adapt','wave_guide')):
  pca=mode in ('wave_mix_pca','wave_guide420_pca');sub=mode.endswith('_420') or mode.startswith('wave_guide');C=np.frombuffer(z[:36],'<f4').reshape(3,3).astype(np.float64) if pca else a3.C
  if pca:
   if not np.isfinite(C).all() or np.max(np.abs(C@C.T-np.eye(3)))>1e-5:raise ValueError('PCA')
   p=36
  out=[]
  for i in range(3):
   hh,ww=((h+1)//2,(w+1)//2) if sub and i else (h,w);a,p=wave_decode(z,p,hh,ww,q,i,sub,pf)
   out.append((guide420(a,out[0],h,w,pf) if mode.startswith('wave_guide') else a3.up420(a,h,w)) if sub and i else a)
  rgb=np.clip(np.rint(np.stack(out,-1)@C+128),0,255).astype(np.uint8)
 elif mode.startswith('bandklt'):rgb,p=band_decode(z,p,h,w,q,pf,mode=='bandklt_cross')
 elif mode in ('dct_mix8','dct_mix16','lap_mix8'):rgb,p=dct_mix_decode(z,p,h,w,q,pf,16 if mode=='dct_mix16' else 8,mode=='lap_mix8')
 elif mode.startswith('poly_mix'):rgb,p=poly_mix_decode(z,p,h,w,q,pf,mode.endswith('_pca'))
 elif mode in ('palette_mix','palette_cat'):rgb,p=palette_decode(z,p,h,w)
 else:rgb,p=fg_decode(z,p,h,w,mode.startswith('poly_residual'))
 if c==4:
  a,p=unpack(z,p,(1,h,w),[0]);a=a[0]
  if a.min()<0 or a.max()>255:raise ValueError('alpha')
  rgb=np.concatenate((rgb,a[...,None].astype(np.uint8)),-1)
 if p!=len(z):raise ValueError('trailing bytes')
 return rgb
def cli():
 p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
 e=s.add_parser('encode');e.add_argument('input');e.add_argument('output');e.add_argument('--q',type=int,default=12);e.add_argument('--mode',choices=MODES,default='bandklt_rd');e.add_argument('--profile',type=int,choices=[0,1],default=0)
 d=s.add_parser('decode');d.add_argument('input');d.add_argument('output');a=p.parse_args()
 if a.cmd=='encode':
  im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'));b=encode(x,a.q,a.mode,a.profile);Path(a.output).write_bytes(b);print(len(b),'bytes')
 else:Image.fromarray(decode(Path(a.input).read_bytes())).save(a.output)
if __name__=='__main__':cli()
