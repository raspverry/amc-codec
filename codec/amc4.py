"""AMC4 independent adaptive-context reference codec; no embedded AVIF/JXL/WebP.
Requires native context.c compiled; decodes AMC1/3/T for compatibility.
"""
import argparse,struct,zlib,math,functools
from pathlib import Path
import numpy as np
from PIL import Image
import amc3 as a3, amc as a1, ctx
HEAD=a3.HEADER
# (transform, block size, lapped, chroma420, PCA color)
MODES={
 'ctx_dct8':('dct',8,False,False,False),
 'ctx_dct16':('dct',16,False,False,False),
 'ctx_lap8':('dct',8,True,False,False),
 'ctx_lap16':('dct',16,True,False,False),
 'ctx_lap16_420':('dct',16,True,True,False),
 'ctx_dct16_pca':('dct',16,False,False,True),
 'ctx_lap8_pca':('dct',8,True,False,True),
 'wave97':('wave',0,False,False,False),
 'wave97_420':('wave',0,False,True,False),
 'wave97_pca':('wave',0,False,False,True),
 'ctx_dct32':('dct',32,False,False,False),
 'ctx_lap32':('dct',32,True,False,False),
 'intra8':('intra',8,False,False,False),
 'intra16':('intra',16,False,False,False),
 'intra8_pca':('intra',8,False,False,True),
 'palette_adaptive':('palette',0,False,False,False),
 'poly_context':('poly',0,False,False,False),
 'poly_context_pca':('poly',0,False,False,True),
 'wave97_rd':('wave_rd',0,False,False,False),
 'wave97_rd_420':('wave_rd',0,False,True,False),
 'wave97_rd_pca':('wave_rd',0,False,False,True),
}
NAMES=list(MODES)
# CDF 9/7 lifting with symmetric extension, float64.
ALPHA=-1.586134342059924; BETA=-0.052980118572961
GAMMA=0.882911075530934; DELTA=0.443506852043971; K=1.1496043988602418
def lift97(x,axis,inverse=False):
 a=np.moveaxis(x,axis,-1).astype(np.float64,copy=True);n=a.shape[-1]
 if n<2:return np.moveaxis(a,-1,axis)
 ne=(n+1)//2;no=n//2;k=np.arange(no);kr=np.minimum(k+1,ne-1)
 l=np.maximum(np.arange(ne)-1,0);r=np.minimum(np.arange(ne),no-1)
 if not inverse:
  e=a[...,::2].copy();o=a[...,1::2].copy()
  o+=ALPHA*(e[...,k]+e[...,kr]);e+=BETA*(o[...,l]+o[...,r])
  o+=GAMMA*(e[...,k]+e[...,kr]);e+=DELTA*(o[...,l]+o[...,r])
  out=np.concatenate((e*K,o/K),axis=-1)
 else:
  e=a[...,:ne]/K;o=a[...,ne:]*K
  e-=DELTA*(o[...,l]+o[...,r]);o-=GAMMA*(e[...,k]+e[...,kr])
  e-=BETA*(o[...,l]+o[...,r]);o-=ALPHA*(e[...,k]+e[...,kr])
  out=np.empty_like(a);out[...,::2]=e;out[...,1::2]=o
 return np.moveaxis(out,-1,axis)
def wave(x,L=4,inverse=False):
 a=np.array(x,np.float64,copy=True);d=a1.dims(*a.shape,L)
 for h,w,_,_ in (d[::-1] if inverse else d):
  z=a[:h,:w];a[:h,:w]=lift97(lift97(z,0,True),1,True) if inverse else lift97(lift97(z,1),0)
 return a
def parent_map(v,shape):
 if v is None:return None
 y=np.minimum(np.arange(shape[0])//2,v.shape[0]-1);x=np.minimum(np.arange(shape[1])//2,v.shape[1]-1)
 return v[np.ix_(y,x)]
def pack(x,groups,parent=None,plain=False):
 # Choose real bytes, all candidates carry reconstruction-identical symbols.
 x=np.asarray(x,np.int32);z=ctx.encode(x,groups,parent)
 raw=a3._oldpkt(x.reshape(x.shape[0]*x.shape[1],x.shape[2]))
 candidates=[b'\x01'+z,b'\x02'+raw]
 if not x.any():return a3._len(b'\x00')
 # Alternative original sparse packet is useful on long flat regions.
 if not plain and x.shape[0]==1:
  candidates.append(b'\x03'+a3.bandpack(x[0]))
 return a3._len(min(candidates,key=len))
def unpack(b,p,shape,groups,parent=None):
 z,p=a3._take(b,p)
 if not z:raise ValueError('empty packet')
 tag=z[0]
 if tag==0:return np.zeros(shape,np.int32),p
 if tag==1:return ctx.decode(z[1:],shape,groups,parent),p
 if tag==2:return a3._readold(z[1:],(shape[0]*shape[1],shape[2])).reshape(shape),p
 if tag==3 and shape[0]==1:
  v,k=a3.bandread(z,1,shape[1:])
  if k!=len(z):raise ValueError('band trailing')
  return v[None],p
 raise ValueError('packet tag')
@functools.lru_cache(maxsize=16)
def freq_groups(n):
 yy,xx=np.indices((n,n));s=(yy+xx).ravel()
 return np.searchsorted([1,2,4,7,11,17,25],s,side='right').astype(np.uint8)
def qstep(q,c,n,sub,lap,profile):
 if profile==0:return a3.steps(q,c,n,sub,lap,1)
 # flatter frequency weighting for RGB PSNR, selectable rather than assuming perception.
 yy,xx=np.indices((n,n));r=np.hypot(yy,xx)/n
 s=q*(.78+.35*r)*(1 if c==0 else 1.10 if not sub else .78)
 if not lap:s[0,0]*=.58
 return np.maximum(.5,s)
def coeff_pack(k):
 bh,bw,n,_=k.shape
 dc=k[...,0,0];diff=np.diff(np.diff(dc,axis=1,prepend=0),axis=0,prepend=0)
 b0=pack(dc[None],[0]);b1=pack(diff[None],[0])
 dcb=min([b'\x00'+b0,b'\x01'+b1],key=len)
 v=k.transpose(2,3,0,1).reshape(n*n,bh,bw)[1:]
 b=pack(v,freq_groups(n)[1:],plain=True)
 old=a3.encode_coeff(k);new=dcb+b
 return a3._len(min([b'\x00'+old,b'\x01'+new],key=len))
def coeff_unpack(b,p,shape):
 z,p=a3._take(b,p);n=shape[-1]
 if z[0]==0:k,t=a3.decode_coeff(z,1,shape)
 elif z[0]==1:
  bh,bw,_,_=shape
  dc,t=unpack(z,2,(1,bh,bw),[0])
  if z[1]==1:dc=np.cumsum(np.cumsum(dc,axis=1,dtype=np.int32),axis=2,dtype=np.int32)
  elif z[1]!=0:raise ValueError('DC mode')
  v,t=unpack(z,t,(n*n-1,bh,bw),freq_groups(n)[1:])
  k=np.concatenate((dc,v)).reshape(n,n,bh,bw).transpose(2,3,0,1)
 else:raise ValueError('transform packet')
 if t!=len(z):raise ValueError('transform trailing')
 return k,p
def dct_encode(x,q,c,n,sub,lap,pf):
 a=a3.analysis(x,n,lap);s=qstep(q,c,n,sub,lap,pf)
 return coeff_pack(a3.quantize(a,s,1 if pf==0 else 0))
def dct_decode(b,p,h,w,q,c,n,sub,lap,pf):
 k,p=coeff_unpack(b,p,a3.shape_for(h,w,n,lap))
 return a3.synthesis(k*qstep(q,c,n,sub,lap,pf),h,w,n,lap),p
@functools.lru_cache(maxsize=4)
def dmat(n):
 j=np.arange(n)[None,:];i=np.arange(n)[:,None]
 a=np.sqrt(2/n)*np.cos(np.pi*(j+.5)*i/n);a[0]/=np.sqrt(2);return a
@functools.lru_cache(maxsize=4)
def grids(n):
 yy,xx=np.indices((n,n));return yy,xx,np.clip(xx+yy+1,0,n-1),np.clip(yy+xx+1,0,n-1)
def predictions(rec,y,x,n):
 top=rec[y-1,x:x+n] if y else np.zeros(n)
 left=rec[y:y+n,x-1] if x else np.zeros(n)
 if not y and x:top=np.full(n,left.mean())
 if not x and y:left=np.full(n,top.mean())
 corner=rec[y-1,x-1] if y and x else (top[0]+left[0])/2
 yy,xx,diag,_=grids(n);t=top[None,:];l=left[:,None]
 dc=np.full((n,n),(top.mean()+left.mean())/2)
 # Predict from already reconstructed samples only. Diagonal extrapolation clipped.
 return np.stack((dc,np.broadcast_to(t,(n,n)),np.broadcast_to(l,(n,n)),
  np.clip(t+l-corner,-224,224),(t*(n-yy)+l*(n-xx))/(2*n-yy-xx),
  top[diag],left[diag]),axis=0)
def intra_encode(x,q,c,n,pf):
 h,w=x.shape;hh=(h+n-1)//n*n;ww=(w+n-1)//n*n
 a=np.pad(x,((0,hh-h),(0,ww-w)),mode='edge');rec=np.zeros_like(a)
 bh,bw=hh//n,ww//n;k=np.zeros((bh,bw,n,n),np.int32);modes=np.zeros((bh,bw),np.int32)
 D=dmat(n);s=qstep(q,c,n,False,False,pf);lam=.23*q*q
 for i in range(bh):
  for j in range(bw):
   y=i*n;z=j*n;pred=predictions(rec,y,z,n);res=a[y:y+n,z:z+n]-pred
   cf=D@res@D.T;lev=np.rint(cf/s).astype(np.int32)
   mag=np.abs(lev);rate=np.sum((mag>0)*(1.7+np.log2(mag+1)),axis=(1,2))
   err=np.sum((cf-lev*s)**2,axis=(1,2))
   ix=int(np.argmin(err+lam*rate));v=lev[ix];modes[i,j]=ix;k[i,j]=v
   rec[y:y+n,z:z+n]=np.clip(pred[ix]+D.T@(v*s)@D,-256,256)
 return pack(modes[None],[0])+coeff_pack(k)
def intra_decode(b,p,h,w,q,c,n,pf):
 shape=a3.shape_for(h,w,n,False);bh,bw,_,_=shape
 modes,p=unpack(b,p,(1,bh,bw),[0]);modes=modes[0]
 if modes.min()<0 or modes.max()>6:raise ValueError('intra modes')
 k,p=coeff_unpack(b,p,shape);rec=np.zeros((bh*n,bw*n),np.float64);D=dmat(n);s=qstep(q,c,n,False,False,pf)
 for i in range(bh):
  for j in range(bw):
   y=i*n;z=j*n
   rec[y:y+n,z:z+n]=np.clip(predictions(rec,y,z,n)[modes[i,j]]+D.T@(k[i,j]*s)@D,-256,256)
 return rec[:h,:w],p
def wstep(q,c,o,l,sub,pf):
 s=q*(.62 if o==0 else (.85 if o==3 else .8))*(1 if c==0 else .78 if sub else 1.13)
 if pf==0 and o:s*=.88**l
 if pf==1 and o:s*=1.05**l
 return max(.5,s)
def wquant(a,s,parent=None,tau=.16):
 z=a/s;k=np.rint(z).astype(np.int32);mag=np.abs(k);m=int(mag.max(initial=0));
 if m==0:return k
 # Conditional histogram derived from source for RDO ONLY; no decoder side model required.
 co=np.zeros(k.shape,np.uint8) if parent is None else np.minimum(np.abs(parent),3).astype(np.uint8)
 b=k.copy()
 for j in range(4):
  mask=co==j
  if not mask.any():continue
  v=k[mask];vv=z[mask];cnt=np.bincount(np.abs(v),minlength=m+1).astype(np.float64)+.5
  rate=-np.log2(cnt/cnt.sum())+(np.arange(m+1)>0)
  opts=np.stack([v,np.sign(v)*np.maximum(np.abs(v)-1,0),np.zeros_like(v)])
  score=(vv[None]-opts)**2+tau*rate[np.abs(opts)]
  b[mask]=opts[np.argmin(score,axis=0),np.arange(len(v))]
 return b
def wencode(x,q,c,sub,pf,rd=False):
 h,w=x.shape;a=wave(x);parts=[];parents={}
 for o,sy,sx,l in a1.bands(h,w,4):
  step=wstep(q,c,o,l,sub,pf);v=a[sy,sx];pm=parent_map(parents.get(o),v.shape)
  k=wquant(v,step,pm,.17 if pf==0 else .34) if rd and o else np.rint(v/step).astype(np.int32)
  pm=None if pm is None else pm[None]
  if o==0:
   diff=np.diff(np.diff(k,axis=1,prepend=0),axis=0,prepend=0)
   parts.append(min([b'\x00'+pack(k[None],[0]),b'\x01'+pack(diff[None],[0])],key=len))
  else:parts.append(pack(k[None],[o],pm))
  parents[o]=k
 return b''.join(parts)
def wdecode(b,p,h,w,q,c,sub,pf):
 a=np.zeros((h,w),np.float64);parents={}
 for o,sy,sx,l in a1.bands(h,w,4):
  shape=a[sy,sx].shape;pm=parent_map(parents.get(o),shape);pm=None if pm is None else pm[None]
  if o==0:flag=b[p];p+=1
  k,p=unpack(b,p,(1,*shape),[o],pm);k=k[0]
  if o==0:
   if flag==1:k=np.cumsum(np.cumsum(k,axis=0,dtype=np.int32),axis=1,dtype=np.int32)
   elif flag!=0:raise ValueError('LL mode')
  parents[o]=k;a[sy,sx]=k*wstep(q,c,o,l,sub,pf)
 return wave(a,inverse=True),p
def matrix(x):
 v=x[::max(1,x.shape[0]//256),::max(1,x.shape[1]//256),:3].astype(np.float64).reshape(-1,3)-128
 # Uncentered 2nd moment also aligns global mean vector; no extra offset parameter.
 _,u=np.linalg.eigh(v.T@v);return np.ascontiguousarray(u[:,::-1].T,dtype='<f4')
def spatial_pack(k):
 # Predictive residual representation measured with real serialized bytes.
 a=np.asarray(k,np.int32)
 diffs=[a,np.diff(a,axis=1,prepend=0),np.diff(a,axis=0,prepend=0),np.diff(np.diff(a,axis=1,prepend=0),axis=0,prepend=0)]
 return a3._len(min([bytes([i])+pack(z[None],[0]) for i,z in enumerate(diffs)]+[b'\x04'+a3.bandpack(a)],key=len))
def spatial_unpack(b,p,shape):
 z,p=a3._take(b,p);tag=z[0]
 if tag==4:k,t=a3.bandread(z,1,shape)
 elif tag<4:
  k,t=unpack(z,1,(1,*shape),[0]);k=k[0]
  if tag in (1,3):k=np.cumsum(k,axis=1,dtype=np.int32)
  if tag in (2,3):k=np.cumsum(k,axis=0,dtype=np.int32)
 else:raise ValueError('spatial mode')
 if t!=len(z):raise ValueError('spatial trailing')
 return k,p
def poly_encode(x,q,c,pf):
 k,base=a3.poly_fit(x);step=max(.5,q*(.65 if c==0 else .82)*(1 if pf==0 else .8))
 r=np.rint((x-base)/step).astype(np.int32)
 return pack(k.reshape(1,1,-1),[0])+spatial_pack(r)
def poly_decode(b,p,h,w,q,c,pf):
 k,p=unpack(b,p,(1,1,len(a3.POLY_TERMS)),[0]);base=a3.poly_synth(k.ravel(),h,w)
 step=max(.5,q*(.65 if c==0 else .82)*(1 if pf==0 else .8));r,p=spatial_unpack(b,p,(h,w))
 return base+r*step,p
def palette_encode(x,q,profile):
 # Adaptive median-cut or fast-octree; not a PNG/GIF/WebP bitstream.
 import zstandard as zs
 im=Image.fromarray(x[...,:3]).quantize(colors=max(2,q),method=Image.Quantize.MEDIANCUT if profile==0 else Image.Quantize.FASTOCTREE,dither=Image.Dither.NONE)
 v=np.asarray(im,dtype=np.uint8);raw=np.array(im.getpalette(),np.uint8).reshape(-1,3)
 used=np.unique(v);colors=raw[used];order=np.argsort(colors.astype(np.float64)@[.2126,.7152,.0722],kind='stable');colors=colors[order];used=used[order]
 remap=np.zeros(256,np.uint8);remap[used]=np.arange(len(used),dtype=np.uint8);idx=remap[v].astype(np.int32)
 zc=zs.ZstdCompressor(level=12);candidates=[]
 for tag,ar in enumerate([idx,np.diff(idx,axis=1,prepend=0),np.diff(idx,axis=0,prepend=0),np.diff(np.diff(idx,axis=1,prepend=0),axis=0,prepend=0)]):
  candidates.append(bytes([tag])+zc.compress(ar.astype(np.uint8).tobytes()))
 candidates.append(b'\x04'+pack(idx[None],[0]))
 return struct.pack('<H',len(colors))+colors.tobytes()+a3._len(min(candidates,key=len))
def palette_decode(b,p,h,w):
 import zstandard as zs
 n=struct.unpack_from('<H',b,p)[0];p+=2
 if not 1<=n<=255:raise ValueError('palette count')
 cl=np.frombuffer(b[p:p+3*n],np.uint8).reshape(n,3);p+=3*n
 z,p=a3._take(b,p);tag=z[0]
 if tag==4:
  v,t=unpack(z,1,(1,h,w),[0]);idx=v[0]
  if t!=len(z):raise ValueError('palette trailing')
 elif tag<4:
  raw=zs.ZstdDecompressor().decompress(z[1:],max_output_size=h*w)
  if len(raw)!=h*w:raise ValueError('palette size')
  idx=np.frombuffer(raw,np.uint8).reshape(h,w).astype(np.int32)
  if tag in (1,3):idx=np.cumsum(idx,axis=1,dtype=np.int32)
  if tag in (2,3):idx=np.cumsum(idx,axis=0,dtype=np.int32)
  idx=idx&255
 else:raise ValueError('palette mode')
 if idx.min()<0 or idx.max()>=n:raise ValueError('palette index')
 return cl[idx],p
def encode(x,q=12,mode='wave97',profile=0):
 if x.dtype!=np.uint8 or x.ndim!=3 or x.shape[-1] not in (3,4):raise ValueError('RGB(A) uint8')
 h,w,c=x.shape
 if not 1<=h*w<=a1.MAX_PIXELS or not 1<=q<=255 or profile not in (0,1) or mode not in MODES:raise ValueError('parameters')
 kind,n,lap,sub,pca=MODES[mode];C=matrix(x) if pca else a3.C
 y=(x[...,:3].astype(np.float64)-128)@C.astype(np.float64).T
 parts=[C.tobytes()] if pca else []
 if kind=='palette':parts.append(palette_encode(x,q,profile))
 for i in range(0 if kind=='palette' else 3):
  plane=a3.down420(y[...,i]) if sub and i else y[...,i]
  parts.append(dct_encode(plane,q,i,n,sub,lap,profile) if kind=='dct' else intra_encode(plane,q,i,n,profile) if kind=='intra' else poly_encode(plane,q,i,profile) if kind=='poly' else wencode(plane,q,i,sub,profile,kind=='wave_rd'))
 if c==4:parts.append(pack(x[...,3][None].astype(np.int32),[0]))
 body=b''.join(parts)
 return HEAD.pack(b'AMC4',w,h,c,NAMES.index(mode),q,profile,len(body),zlib.crc32(body))+body
def decode(b):
 if b[:4] in (b'AMC1',b'AMC3',b'AMCT'):return a3.decode(b)
 magic,w,h,c,m,q,pf,nb,crc=HEAD.unpack_from(b)
 if magic!=b'AMC4' or min(w,h)<1 or w*h>a1.MAX_PIXELS or c not in (3,4) or m>=len(NAMES) or not 1<=q<=255 or pf not in (0,1) or nb!=len(b)-HEAD.size:raise ValueError('header')
 z=b[HEAD.size:]
 if zlib.crc32(z)!=crc:raise ValueError('CRC')
 kind,n,lap,sub,pca=MODES[NAMES[m]];p=0;out=[]
 if pca:
  C=np.frombuffer(z[:36],'<f4').reshape(3,3).astype(np.float64);p=36
  if not np.isfinite(C).all() or np.max(np.abs(C@C.T-np.eye(3)))>1e-5:raise ValueError('invalid color matrix')
 else:C=a3.C
 for i in range(0 if kind=='palette' else 3):
  hh,ww=((h+1)//2,(w+1)//2) if sub and i else (h,w)
  v,p=dct_decode(z,p,hh,ww,q,i,n,sub,lap,pf) if kind=='dct' else intra_decode(z,p,hh,ww,q,i,n,pf) if kind=='intra' else poly_decode(z,p,hh,ww,q,i,pf) if kind=='poly' else wdecode(z,p,hh,ww,q,i,sub,pf)
  out.append(a3.up420(v,h,w) if sub and i else v)
 if kind=='palette':rgb,p=palette_decode(z,p,h,w)
 else:rgb=np.clip(np.rint(np.stack(out,-1)@C+128),0,255).astype(np.uint8)
 if c==4:
  a,p=unpack(z,p,(1,h,w),[0]);a=a[0]
  if a.min()<0 or a.max()>255:raise ValueError('alpha')
  rgb=np.concatenate((rgb,a[...,None].astype(np.uint8)),-1)
 if p!=len(z):raise ValueError('trailing bytes')
 return rgb
def cli():
 p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
 e=s.add_parser('encode');e.add_argument('input');e.add_argument('output');e.add_argument('--q',type=int,default=12);e.add_argument('--mode',choices=NAMES,default='wave97');e.add_argument('--profile',type=int,choices=[0,1],default=0)
 d=s.add_parser('decode');d.add_argument('input');d.add_argument('output');a=p.parse_args()
 if a.cmd=='encode':
  im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'));b=encode(x,a.q,a.mode,a.profile);Path(a.output).write_bytes(b);print(len(b),'bytes')
 else:Image.fromarray(decode(Path(a.input).read_bytes())).save(a.output)
if __name__=='__main__':cli()
