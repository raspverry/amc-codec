"""AF13: quantizer-conditioned, phase-aware learned reconstruction.

An independent AMC wavelet stream plus a small fixed-point nonlinear residual
estimator. No external image codestream or stochastic/generative synthesis.
"""
import argparse,hashlib,json,struct,zlib
from pathlib import Path
import numpy as np
import zstandard as zs
from PIL import Image
import amc as a1,amc3 as a3,amc5 as a5,amc12 as a12

HEAD=struct.Struct('<4sBBIII32s')
OFFSETS=((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1),(-2,0),(2,0),(0,-2),(0,2),(-4,0),(4,0),(0,-4),(0,4))
FEATURES=1+3*len(OFFSETS)
GROUPS=12
SCALE=4096
SHAPE=(GROUPS,FEATURES,3)
MODEL_PATH=Path(__file__).with_name('amc13_model.json')
MODES=('wave_mix','wave_adapt','wave_mix_420','wave_adapt_420','wave_guide420')
STRENGTHS=(2,3,4,5,6) # quarter units; 1.0 = 4
MAXMODEL=2*np.prod(SHAPE)

def check_model(w):
    w=np.asarray(w)
    if w.shape!=SHAPE or w.dtype.kind not in 'iu' or np.any(w < -32768) or np.any(w>32767):
        raise ValueError('AF13 model shape/range')
    return w.astype('<i2')

def raw_model(w):return check_model(w).tobytes()
def model_hash(w):return hashlib.sha256(raw_model(w)).digest()
def load_model(path=MODEL_PATH):return check_model(json.loads(Path(path).read_text())['weights_q12'])

def info(b):
    if len(b)<a3.HEADER.size:raise ValueError('AF13 base header')
    magic,w,h,c,m,q,pf,n,crc=a3.HEADER.unpack_from(b)
    if magic not in (b'AMC5',b'AW12') or not 1<=w*h<=a1.MAX_PIXELS or c not in (3,4) or m>=len(a5.MODES) or a5.MODES[m] not in MODES or not 1<=q<=255 or pf!=0 or n!=len(b)-a3.HEADER.size:
        raise ValueError('AF13 base profile')
    return h,w,c,q

def components(y):
    rgb=y[...,:3].astype(np.int32)
    r,g,b=np.moveaxis(rgb,-1,0)
    return np.stack(((r+2*g+b+2)//4,r-g,b-g),axis=-1)

def features(v,q,start,stop):
    # Integer features. Every offset uses replicated image boundaries.
    h,w=v.shape[:2];ys=np.arange(start,stop);xs=np.arange(w)
    center=v[start:stop];columns=[np.full((*center.shape[:2],1),q,np.int32)]
    activity=np.zeros(center.shape[:2],np.int32)
    for i,(dy,dx) in enumerate(OFFSETS):
        nei=v[np.clip(ys+dy,0,h-1)[:,None],np.clip(xs+dx,0,w-1)[None,:]]
        d=nei-center
        if i<4:activity+=abs(d[...,0])
        columns.append(np.clip(d,-6*q,6*q))
    phase=(ys[:,None]%2)*2+xs[None,:]%2
    # Activity bins computed exclusively from decoded luminance, scaled by q.
    group=3*phase+(activity>4*q).astype(np.int32)+(activity>12*q).astype(np.int32)
    return np.concatenate(columns,axis=-1),group.astype(np.int32)

def predict_numerator(y,q,weights):
    w=check_model(weights).astype(np.int64);v=components(y)
    out=np.zeros((*y.shape[:2],3),np.int64)
    for y0 in range(0,len(y),64):
        y1=min(y0+64,len(y));f,g=features(v,q,y0,y1)
        f=f.reshape(-1,FEATURES);g=g.ravel();a=np.zeros((len(g),3),np.int64)
        for i in range(GROUPS):
            ix=g==i
            if ix.any():a[ix]=f[ix].astype(np.int64)@w[i]
        out[y0:y1]=a.reshape(y1-y0,y.shape[1],3)
    return out

def apply_prediction(y,q,pred,strength):
    if strength not in STRENGTHS:raise ValueError('strength')
    s=pred*strength;den=4*SCALE
    a=np.sign(s)*((abs(s)+den//2)//den)
    # Limit residual magnitude. No guarantee of semantic fidelity: the
    # encoder and benchmark verify reconstruction before selecting a file.
    a=np.clip(a,-2*q,2*q)
    out=y.copy()
    out[...,:3]=np.clip(y[...,:3].astype(np.int64)+a,0,255).astype(np.uint8)
    return out

def correction(y,q,weights,strength=4):
    return apply_prediction(y,q,predict_numerator(y,q,weights),strength)

def wrap(base,weights,strength=4,embedded=False):
    info(base);w=check_model(weights)
    if strength not in STRENGTHS:raise ValueError('strength')
    # Fixed normative model requires exact digest; optional model packet
    # makes the file self-contained independently of the fixed weights.
    m=zs.ZstdCompressor(level=12).compress(raw_model(w)) if embedded else b''
    body=m+base
    return HEAD.pack(b'AF13',int(embedded),strength,len(base),len(m),zlib.crc32(body),model_hash(w))+body

def decode(b,weights=None):
    if len(b)<HEAD.size:raise ValueError('AF13 header')
    magic,flags,s,nb,nm,crc,digest=HEAD.unpack_from(b);body=b[HEAD.size:]
    if magic!=b'AF13' or flags not in (0,1) or bool(nm)!=bool(flags) or nm>MAXMODEL+256 or nb<1 or len(body)!=nb+nm or s not in STRENGTHS or zlib.crc32(body)!=crc:
        raise ValueError('AF13 header/body')
    if flags:
        raw=zs.ZstdDecompressor().decompress(body[:nm],max_output_size=int(MAXMODEL))
        if len(raw)!=MAXMODEL:raise ValueError('AF13 model length')
        weights=np.frombuffer(raw,'<i2').reshape(SHAPE)
    elif weights is None:weights=load_model()
    if model_hash(weights)!=digest:raise ValueError('AF13 model digest')
    base=body[nm:];h,w,c,q=info(base);y=a12.decode(base)
    if y.shape!=(h,w,c):raise ValueError('AF13 dimensions')
    return correction(y,q,weights,s)

def encode(x,q=12,mode='wave_mix',strength=4,embedded=False,weights=None):
    w=load_model() if weights is None else weights
    base=a12.recode(a5.encode(x,q,mode),mosaic=False)
    return wrap(base,w,strength,embedded)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='op',required=True)
    for op in ('encode','decode'):
        a=subs.add_parser(op);a.add_argument('input',type=Path);a.add_argument('output',type=Path)
        if op=='encode':
            a.add_argument('--q',type=int,default=12);a.add_argument('--mode',choices=MODES,default='wave_mix')
            a.add_argument('--strength',type=int,choices=STRENGTHS,default=4);a.add_argument('--embedded',action='store_true')
    a=p.parse_args()
    if a.op=='encode':
        im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'))
        a.output.write_bytes(encode(x,a.q,a.mode,a.strength,a.embedded))
    else:Image.fromarray(decode(a.input.read_bytes())).save(a.output)
if __name__=='__main__':main()
