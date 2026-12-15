"""AD13: learned conditional centroid dequantization for AMC wavelet symbols.

A tiny table estimates signed quantizer-cell centroid displacement. Zero
symbols remain zero; sign and entropy-coded integer symbols are unchanged.
"""
import argparse,hashlib,json,zlib
from pathlib import Path
import numpy as np
import zstandard as zs
from PIL import Image
import amc5,amc12,amc13

SHAPE=(2,2,2,3,4,3)
SCALE=4096
MAXMODEL=2*int(np.prod(SHAPE))
MODES=('wave_mix','wave_adapt','wave_mix_420','wave_adapt_420','wave_guide420')
PATH=Path(__file__).with_name('amc13_latent_model.json')
HEAD=amc13.HEAD
STRENGTHS=(2,3,4,5,6)

def indices(c,o,l,k,parent,mode):
    m=(mode.startswith('wave_adapt'),c!=0,o==3,min(l,2))
    # Nonzero |k| values 1,2,3,4+. Parent counts conditioned on decoder-known
    # integer coefficient; coarse/no parent shares context zero.
    mag=np.clip(abs(k)-1,0,3).astype(np.intp)
    ctx=np.zeros(k.shape,np.intp) if parent is None else np.minimum(abs(parent),2).astype(np.intp)
    return (*map(int,m),mag,ctx)

def check(w):
    w=np.asarray(w)
    if w.shape!=SHAPE or w.dtype.kind not in 'iu' or np.any(abs(w.astype(np.int64))>3072):
        raise ValueError('AD13 table')
    return w.astype('<i2')

def digest(w):return hashlib.sha256(check(w).tobytes()).digest()
def load(path=PATH):return check(json.loads(Path(path).read_text())['weights_q12'])

def synthesis(base,w,strength=4):
    if strength not in STRENGTHS:raise ValueError('AD13 strength')
    w=check(w).astype(np.int64);amc13.info(base)
    def dequant(c,o,l,k,parent,step,mode):
        a=np.clip(w[indices(c,o,l,k,parent,mode)]*strength,-3*SCALE,3*SCALE)
        # Quantized multiplier with exact integer lookup, then the existing
        # float64 CDF9/7 synthesis. Nonzero signs cannot flip.
        return (k+np.sign(k)*a/(4*SCALE))*step
    return amc12.walk_wave(base,dequant=dequant)

def wrap(base,w,strength=4,embedded=False):
    amc13.info(base);w=check(w)
    if strength not in STRENGTHS:raise ValueError('AD13 strength')
    m=zs.ZstdCompressor(level=12).compress(w.tobytes()) if embedded else b''
    body=m+base
    return HEAD.pack(b'AD13',int(embedded),strength,len(base),len(m),zlib.crc32(body),digest(w))+body

def decode(b,w=None):
    if len(b)<HEAD.size:raise ValueError('AD13 short header')
    magic,flags,s,nb,nm,crc,d=HEAD.unpack_from(b);body=b[HEAD.size:]
    if magic!=b'AD13' or flags not in (0,1) or bool(nm)!=bool(flags) or nm>MAXMODEL+256 or nb<1 or len(body)!=nb+nm or s not in STRENGTHS or zlib.crc32(body)!=crc:
        raise ValueError('AD13 header')
    if flags:
        raw=zs.ZstdDecompressor().decompress(body[:nm],max_output_size=MAXMODEL)
        if len(raw)!=MAXMODEL:raise ValueError('AD13 model size')
        w=np.frombuffer(raw,'<i2').reshape(SHAPE)
    elif w is None:w=load()
    if digest(w)!=d:raise ValueError('AD13 model digest')
    return synthesis(body[nm:],w,s)

def encode(x,q=12,mode='wave_mix',strength=4,embedded=False,w=None):
    w=load() if w is None else w
    base=amc12.recode(amc5.encode(x,q,mode),mosaic=False)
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
