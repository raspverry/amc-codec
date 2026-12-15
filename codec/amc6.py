"""Independent AMC6 experimental adaptive block transform tree and separable image-specific KLT.
Legacy AMC1/3/4/5 decode. No standard image codestream embedded.
"""
import struct,zlib,math,argparse
from pathlib import Path
import numpy as np
from scipy.fft import dctn,idctn
import zstandard as zs
from PIL import Image
import amc as a1,amc3 as a3,amc4 as a4,amc5 as a5
HEAD=a3.HEADER
MODES=['tree32','tree64','tree32_420','tree32_pca','pyramid32','pyramid32_420','sepklt8','sepklt8_420']
def step(q,c,n,pf):
 # Orthogonal block coefficient energy, preserve DC, mild radial variation.
 yy,xx=np.indices((n,n));r=np.hypot(yy,xx)/n
 s=q*(.69+.52*r if pf==0 else .82+.22*r)*(1 if c==0 else 1.10)
 s[0,0]*=.68
 return np.maximum(.5,s)
def blocks(x,n):
 h,w=x.shape;return x.reshape(h//n,n,w//n,n).transpose(0,2,1,3)
def unblock(x):
 bh,bw,n,_=x.shape;return x.transpose(0,2,1,3).reshape(bh*n,bw*n)
def rate_est(k,n):
 # Per-frequency radial-group empirical marginal, sign one bit if nonzero.
 # A proxy only; actual output bytes are measured, not estimated as final rates.
 m=np.abs(k);g=a4.freq_groups(n).reshape(n,n);r=np.zeros(k.shape[:2],np.float64)
 for i in range(8):
  a=m[...,g==i]
  if a.size==0:continue
  cnt=np.bincount(a.ravel()).astype(np.float64)+.5;p=cnt/cnt.sum()
  r+=np.sum(-np.log2(p[a])+(a>0),axis=-1)
 return r
def fit_tree(x,q,c,root,pf):
 h,w=x.shape;hh=(h+root-1)//root*root;ww=(w+root-1)//root*root
 src=np.pad(x,((0,hh-h),(0,ww-w)),mode='edge');ks={};cost={};splits={}
 sizes=[];n=4
 while n<=root:sizes.append(n);n*=2
 for n in sizes:
  cf=dctn(blocks(src,n),axes=(-2,-1),norm='ortho');st=step(q,c,n,pf)
  k=np.rint(cf/st).astype(np.int32)
  # Actual SSE in orthonormal transform domain; entropy estimate trained on these candidate coefficients only.
  er=np.sum((cf-k*st)**2,axis=(-2,-1));rt=rate_est(k,n)
  # R + lambda D, normalized: larger q increases expected coefficient quantization noise.
  leaf=rt+er/(q*q*(.12 if pf==0 else .22))+1.2
  ks[n]=k
  if n==4:cost[n]=leaf;continue
  sub=cost[n//2].reshape(leaf.shape[0],2,leaf.shape[1],2).sum(axis=(1,3))+1.1
  split=sub<leaf;splits[n]=split;cost[n]=np.minimum(leaf,sub)
 flags=[];leaves={n:[] for n in sizes};coords={n:[] for n in sizes}
 def visit(y,x,n):
  iy=y//n;ix=x//n
  sp=n>4 and bool(splits[n][iy,ix])
  if n>4:flags.append(int(sp))
  if sp:
   m=n//2
   for dy,dx in [(0,0),(0,m),(m,0),(m,m)]:visit(y+dy,x+dx,m)
  else:leaves[n].append(ks[n][iy,ix]);coords[n].append((y,x))
 for y in range(0,hh,root):
  for x in range(0,ww,root):visit(y,x,root)
 return flags,leaves,coords,(hh,ww),sizes
def flags_pack(flags):
 raw=np.packbits(np.asarray(flags,np.uint8),bitorder='little').tobytes();z=zs.ZstdCompressor(level=6).compress(raw)
 return struct.pack('<I',len(flags))+a3._len(min([b'\x00'+raw,b'\x01'+z],key=len))
def flags_read(b,p,hh,ww,root):
 nn=struct.unpack_from('<I',b,p)[0];p+=4;z,p=a3._take(b,p);nbytes=(nn+7)//8
 if nn>hh*ww//4:raise ValueError('flag count')
 if z[0]==0:raw=z[1:]
 elif z[0]==1:raw=zs.ZstdDecompressor().decompress(z[1:],max_output_size=nbytes)
 else:raise ValueError('flag')
 if len(raw)!=nbytes:raise ValueError('flag length')
 f=np.unpackbits(np.frombuffer(raw,np.uint8),bitorder='little')[:nn];j=0;coords={n:[] for n in [4,8,16,32,64] if n<=root}
 def visit(y,x,n):
  nonlocal j
  split=False
  if n>4:
   if j>=len(f):raise ValueError('tree truncated')
   split=bool(f[j]);j+=1
  if split:
   m=n//2
   for dy,dx in [(0,0),(0,m),(m,0),(m,m)]:visit(y+dy,x+dx,m)
  else:coords[n].append((y,x))
 for y in range(0,hh,root):
  for x in range(0,ww,root):visit(y,x,root)
 if j!=len(f):raise ValueError('tree trailing')
 return coords,p
def coeff_pack(k):
 # Pool every leaf of a given size; DC and frequency-major AC grouped globally, not per block.
 l,n,_=k.shape;v=k.transpose(1,2,0).reshape(n*n,1,l)
 dc=v[:1];diff=np.diff(dc,axis=2,prepend=0)
 dcpart=min([b'\x00'+a5.pack(dc,[0],predict=True),b'\x01'+a5.pack(diff,[0],predict=True)],key=len)
 new=b'\x01'+dcpart+a5.pack(v[1:],a4.freq_groups(n)[1:],plain=True)
 old=b'\x00'+a4.coeff_pack(k[None]) if n<=32 else new
 return a3._len(min([new,old],key=len))
def coeff_read(b,p,l,n):
 z,p=a3._take(b,p)
 if z[0]==0:k,t=a4.coeff_unpack(z,1,(1,l,n,n));k=k[0]
 elif z[0]==1:
  dc,t=a5.unpack(z,2,(1,1,l),[0])
  if z[1]==1:dc=np.cumsum(dc,axis=2,dtype=np.int32)
  elif z[1]!=0:raise ValueError('DC')
  v,t=a5.unpack(z,t,(n*n-1,1,l),a4.freq_groups(n)[1:]);k=np.concatenate((dc,v)).reshape(n,n,l).transpose(2,0,1)
 else:raise ValueError('coeff')
 if t!=len(z):raise ValueError('coeff trailing')
 return k,p
def tree_encode(x,q,c,root,pf):
 f,k,coords,(hh,ww),sizes=fit_tree(x,q,c,root,pf);parts=[flags_pack(f)];out=np.zeros((hh,ww))
 for n in sizes:
  if not k[n]:continue
  a=np.stack(k[n]);parts.append(coeff_pack(a))
  rec=idctn(a*step(q,c,n,pf),axes=(-2,-1),norm='ortho')
  for (y,z),v in zip(coords[n],rec):out[y:y+n,z:z+n]=v
 return b''.join(parts),out[:x.shape[0],:x.shape[1]]
def tree_decode(b,p,h,w,q,c,root,pf):
 hh=(h+root-1)//root*root;ww=(w+root-1)//root*root;coords,p=flags_read(b,p,hh,ww,root);out=np.zeros((hh,ww))
 for n,ls in coords.items():
  if not ls:continue
  k,p=coeff_read(b,p,len(ls),n);rec=idctn(k*step(q,c,n,pf),axes=(-2,-1),norm='ortho')
  for (y,z),v in zip(ls,rec):out[y:y+n,z:z+n]=v
 return out[:h,:w],p
def pyramid_encode(x,q,c,pf):
 h,w=x.shape;small=a3.down420(a3.down420(x));low,rec=tree_encode(small,max(1,q//2),c,16,pf)
 base=a3.up420(a3.up420(rec,(h+1)//2,(w+1)//2),h,w);high,_=tree_encode(x-base,q,c,32,pf)
 return a3._len(low)+high
def pyramid_decode(b,p,h,w,q,c,pf):
 low,p=a3._take(b,p);hh,ww=(h+3)//4,(w+3)//4
 rec,t=tree_decode(low,0,hh,ww,max(1,q//2),c,16,pf)
 if t!=len(low):raise ValueError('pyramid')
 base=a3.up420(a3.up420(rec,(h+1)//2,(w+1)//2),h,w)
 r,p=tree_decode(b,p,h,w,q,c,32,pf);return base+r,p
def klt_mat(cov):
 vals,U=np.linalg.eigh(cov);C=U[:,::-1].T
 for i in range(len(C)):
  if C[i,np.argmax(abs(C[i]))]<0:C[i]*=-1
 v=np.rint(C*16384).astype('<i2');return v.astype(np.float64)/16384,v.tobytes()
def sepklt_encode(x,q,c,pf):
 h,w=x.shape;n=8;hh=(h+n-1)//n*n;ww=(w+n-1)//n*n
 a=blocks(np.pad(x,((0,hh-h),(0,ww-w)),mode='edge'),n).reshape(-1,n,n)
 # Estimate separable KLT on zero-mean blocks; retain separate mean direction using fixed DCT DC.
 D=a4.dmat(n);dc=D@a@D.T;dc[:,0,0]=0
 # In the DCT domain learn rotation restricted to non-DC axis subspace; constant remains fixed.
 covr=np.einsum('bij,bkj->ik',dc,dc);covc=np.einsum('bji,bjk->ik',dc,dc)
 R,rb=klt_mat(covr[1:,1:]);C,cb=klt_mat(covc[1:,1:])
 A=np.eye(n);B=np.eye(n);A[1:,1:]=R;B[1:,1:]=C
 coeff=A@(D@a@D.T)@B.T;s=step(q,c,n,pf);k=np.rint(coeff/s).astype(np.int32)
 return rb+cb+coeff_pack(k)
def sepklt_decode(b,p,h,w,q,c,pf):
 n=8;nb=2*(n-1)**2;R=np.frombuffer(b[p:p+nb],'<i2').reshape(n-1,n-1).astype(np.float64)/16384;p+=nb
 C=np.frombuffer(b[p:p+nb],'<i2').reshape(n-1,n-1).astype(np.float64)/16384;p+=nb
 if max(np.max(abs(R@R.T-np.eye(n-1))),np.max(abs(C@C.T-np.eye(n-1))))>5e-4:raise ValueError('KLT')
 A=np.eye(n);B=np.eye(n);A[1:,1:]=R;B[1:,1:]=C;D=a4.dmat(n);hh=(h+n-1)//n*n;ww=(w+n-1)//n*n
 k,p=coeff_read(b,p,hh//n*(ww//n),n)
 cf=np.linalg.inv(A)@(k*step(q,c,n,pf))@np.linalg.inv(B.T)
 rec=D.T@cf@D;return unblock(rec.reshape(hh//n,ww//n,n,n))[:h,:w],p
def encode(x,q=12,mode='tree32',profile=0):
 if x.dtype!=np.uint8 or x.ndim!=3 or x.shape[-1] not in (3,4):raise ValueError('RGB(A)')
 h,w,c=x.shape
 if not 1<=h*w<=a1.MAX_PIXELS or not 1<=q<=255 or profile not in (0,1) or mode not in MODES:raise ValueError('parameters')
 pca=mode.endswith('_pca');sub=mode.endswith('_420');C=a4.matrix(x) if pca else a3.C
 y=(x[...,:3].astype(np.float64)-128)@C.astype(np.float64).T
 parts=[C.tobytes()] if pca else []
 for i in range(3):
  a=a3.down420(y[...,i]) if sub and i else y[...,i]
  if mode.startswith('pyramid'):parts.append(pyramid_encode(a,q,i,profile))
  elif mode.startswith('sepklt'):parts.append(sepklt_encode(a,q,i,profile))
  else:parts.append(tree_encode(a,q,i,64 if mode=='tree64' else 32,profile)[0])
 if c==4:parts.append(a5.pack(x[...,3][None].astype(np.int32),[0],predict=True))
 body=b''.join(parts)
 return HEAD.pack(b'AMC6',w,h,c,MODES.index(mode),q,profile,len(body),zlib.crc32(body))+body
def decode(b):
 if b[:4]!=b'AMC6':return a5.decode(b)
 magic,w,h,c,m,q,pf,nb,crc=HEAD.unpack_from(b)
 if min(w,h)<1 or w*h>a1.MAX_PIXELS or c not in (3,4) or m>=len(MODES) or not 1<=q<=255 or pf not in (0,1) or nb!=len(b)-HEAD.size:raise ValueError('header')
 z=b[HEAD.size:]
 if zlib.crc32(z)!=crc:raise ValueError('CRC')
 mode=MODES[m];pca=mode.endswith('_pca');sub=mode.endswith('_420');p=0;C=a3.C
 if pca:
  C=np.frombuffer(z[:36],'<f4').reshape(3,3).astype(np.float64);p=36
  if not np.isfinite(C).all() or np.max(abs(C@C.T-np.eye(3)))>1e-5:raise ValueError('PCA')
 out=[]
 for i in range(3):
  hh,ww=((h+1)//2,(w+1)//2) if sub and i else (h,w)
  if mode.startswith('pyramid'):v,p=pyramid_decode(z,p,hh,ww,q,i,pf)
  elif mode.startswith('sepklt'):v,p=sepklt_decode(z,p,hh,ww,q,i,pf)
  else:v,p=tree_decode(z,p,hh,ww,q,i,64 if mode=='tree64' else 32,pf)
  out.append(a5.guide420(v,out[0],h,w,pf) if sub and i else v)
 rgb=np.clip(np.rint(np.stack(out,-1)@C+128),0,255).astype(np.uint8)
 if c==4:
  a,p=a5.unpack(z,p,(1,h,w),[0]);a=a[0]
  if a.min()<0 or a.max()>255:raise ValueError('alpha')
  rgb=np.concatenate((rgb,a[...,None].astype(np.uint8)),-1)
 if p!=len(z):raise ValueError('trailing bytes')
 return rgb
def cli():
 p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
 e=s.add_parser('encode');e.add_argument('input');e.add_argument('output');e.add_argument('--q',type=int,default=12);e.add_argument('--mode',choices=MODES,default='tree32');e.add_argument('--profile',type=int,choices=[0,1],default=0)
 d=s.add_parser('decode');d.add_argument('input');d.add_argument('output');a=p.parse_args()
 if a.cmd=='encode':
  im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'));z=encode(x,a.q,a.mode,a.profile);Path(a.output).write_bytes(z);print(len(z),'bytes')
 else:Image.fromarray(decode(Path(a.input).read_bytes())).save(a.output)
if __name__=='__main__':cli()
