"""AMC12 exact-reconstruction adaptive context recoder and standalone decoder.

New magic values distinguish wave (AW12), AMC10 transform (AM12), AMC11
neural-lifting (AL12), and pixel-domain band allocation (AR12). Legacy
files remain decodable by their legacy decoders.
No embedded source image or external codec. Shared AL12 requires its model.
"""
import argparse,hashlib,zlib
from pathlib import Path
import numpy as np
from PIL import Image
import amc as a1,amc3 as a3,amc4 as a4,amc5 as a5,amc10 as a10,amc11 as a11,amc8,ctx12

WAVE_MODES=('wave_mix','wave_mix_420','wave_mix_pca','wave_adapt','wave_adapt_420','wave_guide420','wave_guide420_pca')
MAX_SYMBOLS=a1.MAX_PIXELS*16


def candidate(k,g,parent,old,prefix,stats=None,predict=True,mosaic=True):
    # The exact original packet always competes. A new packet is chosen only
    # after including its mode tag, slopes, arithmetic bytes, and outer tag.
    if not k.size or k.size>MAX_SYMBOLS:return old
    d={}
    b=ctx12.best(k,g,parent,predict=predict,stats=d,mosaic=mosaic)
    if b is None:return old
    z=prefix+b
    if stats is not None:
        stats['packets_tested']=stats.get('packets_tested',0)+1
        stats['native_trials']=stats.get('native_trials',0)+sum(m<5 for m in d['sizes'])
        stats['mosaic_trials']=stats.get('mosaic_trials',0)+sum(m>=5 for m in d['sizes'])
    if len(z)<len(old):
        if stats is not None:
            stats['packets_improved']=stats.get('packets_improved',0)+1
            modes=stats.setdefault('modes',{})
            m=str(b[0]);modes[m]=modes.get(m,0)+1
        return z
    return old


def read_wave_packet(body,pos,shape,g,par,rec,stats,mosaic):
    start=pos
    if body[pos]==5:
        z,pos=a3._take(body,pos+1);k=ctx12.decode(z,shape,g,par)
    else:k,pos=a5.unpack(body,pos,shape,g,par)
    p=body[start:pos]
    if rec:
        b=ctx12.best(k,g,par,stats=(d:={}),mosaic=mosaic)
        if b is not None:
            stats['packets_tested']=stats.get('packets_tested',0)+1
            stats['native_trials']=stats.get('native_trials',0)+sum(m<5 for m in d['sizes'])
            stats['mosaic_trials']=stats.get('mosaic_trials',0)+sum(m>=5 for m in d['sizes'])
            z=b'\x05'+a3._len(b)
            if len(z)<len(p):
                p=z;stats['packets_improved']=stats.get('packets_improved',0)+1
                m=str(b[0]);ms=stats.setdefault('modes',{});ms[m]=ms.get(m,0)+1
    return k,pos,p


def walk_wave(b,rec=False,stats=None,mosaic=True,dequant=None):
    magic,w,h,c,m,q,pf,nb,crc=a5.HEAD.unpack_from(b);z=b[a5.HEAD.size:]
    if magic not in (b'AMC5',b'AW12') or not 1<=w*h<=a1.MAX_PIXELS or c not in (3,4) or m>=len(a5.MODES) or not 1<=q<=255 or pf not in (0,1) or nb!=len(z) or zlib.crc32(z)!=crc:raise ValueError('wave header')
    mode=a5.MODES[m]
    if mode not in WAVE_MODES:raise ValueError('unsupported AMC5 mode')
    pca=mode in ('wave_mix_pca','wave_guide420_pca');sub=mode.endswith('_420') or mode.startswith('wave_guide')
    C=np.frombuffer(z[:36],'<f4').reshape(3,3).astype(np.float64) if pca else a3.C
    if pca and (not np.isfinite(C).all() or np.max(abs(C@C.T-np.eye(3)))>1e-5):raise ValueError('PCA')
    p=36 if pca else 0;parts=[z[:p]];out=[]
    for i in range(3):
        hh,ww=((h+1)//2,(w+1)//2) if sub and i else (h,w)
        a=np.zeros((hh,ww),np.float64);parents={}
        for o,sy,sx,l in a1.bands(hh,ww,4):
            sh=a[sy,sx].shape;pm=a4.parent_map(parents.get(o),sh);pr=None if pm is None else pm[None]
            if o==0:f=z[p];p+=1;parts.append(bytes((f,)))
            k,p,packet=read_wave_packet(z,p,(1,*sh),[o],pr,rec,stats,mosaic);parts.append(packet);k=k[0]
            if o==0:
                if f==1:k=np.cumsum(np.cumsum(k,axis=0,dtype=np.int32),axis=1,dtype=np.int32)
                elif f!=0:raise ValueError('LL mode')
            step=a4.wstep(q,i,o,l,sub,pf)
            a[sy,sx]=k*step if dequant is None or o==0 else dequant(i,o,l,k,pm,step,mode)
            parents[o]=k
        a=a4.wave(a,inverse=True)
        out.append((a5.guide420(a,out[0],h,w,pf) if mode.startswith('wave_guide') else a3.up420(a,h,w)) if sub and i else a)
    rgb=np.clip(np.rint(np.stack(out,-1)@C+128),0,255).astype(np.uint8)
    if c==4:
        k,p,packet=read_wave_packet(z,p,(1,h,w),[0],None,rec,stats,mosaic);parts.append(packet)
        if k.min()<0 or k.max()>255:raise ValueError('alpha')
        rgb=np.concatenate((rgb,k[0,...,None].astype(np.uint8)),axis=-1)
    if p!=len(z):raise ValueError('wave trailing')
    if not rec:return rgb
    body=b''.join(parts)
    return a5.HEAD.pack(b'AW12',w,h,c,m,q,pf,len(body),zlib.crc32(body))+body


def scalar_symbols(z,shape,o,parent):
    k,p=a5.unpack(z,1,shape,[o]*shape[0],parent)
    if p!=len(z):raise ValueError('scalar trailing')
    return k


def block_symbols(z,h,w,model):
    sh=((h+1)//2,(w+1)//2,a10.DIM);t=z[0]
    if t==2:return a10.static_unpack(z[1:],sh,model)
    if t==4:return a10.static_unpack(z[2:],sh,model,z[1]-2)
    if t==5:
        if not np.array_equal(model[0],np.eye(a10.DIM)):raise ValueError('spatial identity')
        a,p=a5.unpack(z,1,(3,h,w),[0,1,2])
        if p!=len(z):raise ValueError('spatial trailing')
        return a10.vectors(a.transpose(1,2,0))
    k,p=a5.unpack(z,1,(a10.DIM,*sh[:2]),[i%3 for i in range(a10.DIM)])
    if p!=len(z):raise ValueError('block trailing')
    return k.transpose(1,2,0)


def band10(z,h,w,step,o,model,parent,rec,stats,mosaic):
    t=z[0]
    if t==6:
        if len(z)<3 or not 1<=z[1]<len(a10.STEP_MULT) or z[2]==6:raise ValueError('band step')
        y,p=band10(z[2:],h,w,step*a10.STEP_MULT[z[1]],o,model,parent,rec,stats,mosaic)
        return y,z[:2]+p
    if t in (0,1,7):
        sh=(3,h,w);par=None if parent is None else np.broadcast_to(parent,sh);kind=t if t<2 else z[1]
        if kind not in (0,1) or kind==1 and o!=0:raise ValueError('LL kind')
        k=ctx12.decode(z[2:],sh,[o]*3,par) if t==7 else scalar_symbols(z,sh,o,par)
        packet=candidate(k,[o]*3,par,z,bytes((7,kind)),stats,mosaic=mosaic) if rec else z
        if kind==1:k=np.cumsum(np.cumsum(k,axis=1,dtype=np.int32),axis=2,dtype=np.int32)
        return k.transpose(1,2,0)*step,packet
    if t not in (2,3,4,5,8,9) or model is None or o==0:raise ValueError('block tag')
    sh=((h+1)//2,(w+1)//2,a10.DIM)
    if t==8:k=ctx12.decode(z[1:],(a10.DIM,*sh[:2]),[i%3 for i in range(a10.DIM)]).transpose(1,2,0)
    elif t==9:
        if not np.array_equal(model[0],np.eye(a10.DIM)):raise ValueError('spatial')
        k=a10.vectors(ctx12.decode(z[1:],(3,h,w),[0,1,2]).transpose(1,2,0))
    else:k=block_symbols(z,h,w,model)
    packet=z
    if rec:
        packet=candidate(k.transpose(2,0,1),[i%3 for i in range(a10.DIM)],None,packet,b'\x08',stats,mosaic=mosaic)
        if np.array_equal(model[0],np.eye(a10.DIM)):
            packet=candidate(a10.unvectors(k,h,w).transpose(2,0,1),[0,1,2],None,packet,b'\x09',stats,mosaic=mosaic)
    return a10.unvectors(a10.learned_synth(k,model)*step,h,w),packet


def walk10(b,rec=False,stats=None,mosaic=True):
    magic,w,h,c,q,m,flags,nm,nt,na,crc=a10.HEAD.unpack_from(b);body=b[a10.HEAD.size:]
    if magic not in (b'AM10',b'AM12') or not 1<=w*h<=a1.MAX_PIXELS or c not in (3,4) or not 1<=q<=255 or m>=len(a10.MODES) or flags or (c==4)!=(na>0) or len(body)!=nm+nt+na or zlib.crc32(body)!=crc:raise ValueError('AM10 header')
    if (m==0 and nm) or (m in (1,2) and not nm and w>=2 and h>=2):raise ValueError('model mode')
    model=a10.read_model(body[:nm]) if nm else None;tree=body[nm:nm+nt];p=0;co=np.zeros((h,w,3),float);parents={};parts=[]
    for o,sy,sx,l in a1.bands(h,w,4):
        v=co[sy,sx];step=a4.wstep(q,0,o,l,False,0);par=a4.parent_map(parents.get(o),v.shape[:2])
        z,p=a3._take(tree,p);y,pkt=band10(z,*v.shape[:2],step,o,model,par,rec,stats,mosaic);co[sy,sx]=y;parents[o]=a10.parent_scale(y,step);parts.append(a3._len(pkt))
    if p!=nt:raise ValueError('trailing')
    if rec:
        tree=b''.join(parts);body=body[:nm]+tree+body[nm+nt:]
        return a10.HEAD.pack(b'AM12',w,h,c,q,m,flags,nm,len(tree),na,zlib.crc32(body))+body
    y=a10.synth(co)
    if c==4:y=np.concatenate((y,amc8.unpack_z(body[-na:],(h,w,1),'u1')),-1)
    return y


def walk11(b,external_model=None,rec=False,stats=None,mosaic=True):
    magic,w,h,c,q,levels,flags,nm,nt,na,crc=a11.HEAD.unpack_from(b);body=b[a11.HEAD.size:]
    if magic not in (b'AM11',b'AL12') or not 1<=w*h<=a1.MAX_PIXELS or c not in (3,4) or not 1<=q<=255 or not 1<=levels<=4 or flags not in (0,1) or (c==4)!=(na>0) or nm<1 or nt<1 or len(body)!=nm+nt+na or zlib.crc32(body)!=crc:raise ValueError('AM11 header')
    if flags:
        if nm!=32 or external_model is None or hashlib.sha256(external_model).digest()!=body[:nm]:raise ValueError('external model hash')
        mb=external_model
    else:mb=body[:nm]
    model,ml,width=a11.read_model(mb)
    if ml!=levels:raise ValueError('levels mismatch')
    ph=((h+(1<<levels)-1)//(1<<levels))*(1<<levels);pw=((w+(1<<levels)-1)//(1<<levels))*(1<<levels)
    if ph*pw>MAX_SYMBOLS:raise ValueError('padded dimensions')
    tree=body[nm:nm+nt];parts=[];pos=0;ds=[None]*levels;previous=None
    for name,hh,ww,cc in [('coarse',ph>>levels,pw>>levels,3)]+[(str(i),ph>>(i+1),pw>>(i+1),9) for i in reversed(range(levels))]:
        ctx=None if name=='coarse' else a11.context_index(previous[None],int(name)==levels-1)[0]
        par=None if ctx is None else np.broadcast_to(ctx,(cc,hh,ww))
        groups=[i%8 for i in range(cc)];z,pos=a3._take(tree,pos)
        if z[0]==4:k=ctx12.decode(z[1:],(cc,hh,ww),groups,par).transpose(1,2,0)
        else:k=a11.entropy_read(z,(hh,ww,cc),ctx)
        if rec:z=candidate(k.transpose(2,0,1),groups,par,z,b'\x04',stats,mosaic=mosaic)
        parts.append(a3._len(z));step,_=a11.quant_params(model,name,q);previous=k;v=(k*step)[None]
        if name=='coarse':L=v
        else:ds[int(name)]=v
    if pos!=nt:raise ValueError('trailing latent data')
    if rec:
        t=b''.join(parts);body=body[:nm]+t+body[nm+nt:]
        return a11.HEAD.pack(b'AL12',w,h,c,q,levels,flags,nm,len(t),na,zlib.crc32(body))+body
    y=np.clip(np.rint(a11.synthesis(L,ds,model,a11.OPS)[0,:h,:w]*128+128),0,255).astype(np.uint8)
    if c==4:y=np.concatenate((y,amc8.unpack_z(body[-na:],(h,w,1),'u1')),-1)
    return y


def recode(blob,external_model=None,stats=None,mosaic=True):
    """New format only if strictly smaller; otherwise return original."""
    if stats is None:stats={}
    magic=blob[:4]
    if magic==b'AR12':
        import amc12_rd
        return amc12_rd.recode(blob,stats)
    if magic in (b'AMC5',b'AW12'):result=walk_wave(blob,True,stats,mosaic)
    elif magic in (b'AM10',b'AM12'):result=walk10(blob,True,stats,mosaic)
    elif magic in (b'AM11',b'AL12'):result=walk11(blob,external_model,True,stats,mosaic)
    else:raise ValueError('expected supported AMC5 wave, AMC10 or AMC11 file')
    return result if len(result)<len(blob) else blob


def decode(blob,external_model=None):
    magic=blob[:4]
    if magic==b'AR12':
        import amc12_rd
        return amc12_rd.decode(blob)
    if magic==b'AW12':return walk_wave(blob)
    if magic==b'AM12':return walk10(blob)
    if magic==b'AL12':return walk11(blob,external_model)
    if magic==b'AMC5':return a5.decode(blob)
    if magic==b'AM10':return a10.decode(blob)
    if magic==b'AM11':return a11.decode(blob,external_model)
    raise ValueError('unsupported format')


def encode(x,q,mode='wave_mix',model_bytes=None,shared=False,stats=None,profile=0):
    if mode in WAVE_MODES:b=a5.encode(x,q,mode,profile)
    elif mode=='scalar':b=a10.encode(x,q,mode)
    elif mode=='hybrid':
        if model_bytes is None:raise ValueError('AMC10 model required')
        b=a10.encode(x,q,mode,model_bytes,calibrate=True)
    elif mode=='neural':
        if model_bytes is None:raise ValueError('AMC11 model required')
        b=a11.encode(x,q,model_bytes,shared)
    else:raise ValueError('mode')
    return recode(b,model_bytes if shared else None,stats)


def cli():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='op',required=True)
    e=s.add_parser('encode');d=s.add_parser('decode');r=s.add_parser('recode')
    for sub in (e,d,r):
        sub.add_argument('input',type=Path);sub.add_argument('output',type=Path);sub.add_argument('--model',type=Path)
    e.add_argument('--q',type=int,default=8);e.add_argument('--mode',choices=(*WAVE_MODES,'scalar','hybrid','neural'),default='wave_mix')
    e.add_argument('--profile',type=int,choices=(0,1),default=0);e.add_argument('--shared',action='store_true')
    a=p.parse_args();mb=None
    if a.model:
        mb=(a10.load_model(a.model) if a.op=='encode' and a.mode=='hybrid' else a11.load_model(a.model))
    if a.op=='encode':
        im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'))
        a.output.write_bytes(encode(x,a.q,a.mode,mb,a.shared,profile=a.profile))
    elif a.op=='decode':Image.fromarray(decode(a.input.read_bytes(),mb)).save(a.output)
    else:a.output.write_bytes(recode(a.input.read_bytes(),mb))
if __name__=='__main__':cli()
