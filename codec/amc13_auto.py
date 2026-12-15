"""AF13/AD13 quality-constrained profile selection with AMC12 fallback."""
import argparse,math
from pathlib import Path
import numpy as np
from PIL import Image
import amc5,amc12,amc13 as af,amc13_latent as ad

MODES=('wave_mix','wave_adapt','wave_mix_420')
GRID=(2,4,6,9,13,18,25,36,50,72)

def decode(b):
    if b[:4]==b'AF13':return af.decode(b)
    if b[:4]==b'AD13':return ad.decode(b)
    return amc12.decode(b)

def mse(x,y):return float(np.mean((x[...,:3].astype(np.float64)-y[...,:3])**2))

def encode(x,target=40.,embedded=True,modes=MODES):
    """Search a finite quantizer grid + floor boundary; no optimality claim.

    The fixed-model variant requires the released decoder weights. The
    default includes model bytes and falls back to the unmodified AMC12
    candidate when the learned reconstruction does not provide a cheaper
    full file above the quality floor.
    """
    if not 25<=target<=50:raise ValueError('target')
    lim=65025*10**(-target/10);aw=af.load_model();dw=ad.load();best=None
    for mode in modes:
        cache={}
        def trial(q):
            if q in cache:return cache[q]
            base=amc5.encode(x,q,mode);y=amc5.decode(base);pred=af.predict_numerator(y,q,aw)
            fs=min((mse(x,af.apply_prediction(y,q,pred,s)),s) for s in af.STRENGTHS)
            ds=min((mse(x,ad.synthesis(base,dw,s)),s) for s in ad.STRENGTHS)
            cache[q]=(base,mse(x,y),fs,ds)
            return cache[q]
        for q in GRID:trial(q)
        for i in (1,2,3):
            def distortion(q):
                r=trial(q)[i];return r if i==1 else r[0]
            ok=[q for q in list(cache) if distortion(q)<=lim]
            if not ok:trial(1);ok=[q for q in list(cache) if distortion(q)<=lim]
            if not ok:continue
            lo=max(ok);hi=min([q for q in cache if q>lo and distortion(q)>lim] or [min(255,2*lo)])
            while hi-lo>1:
                q=(lo+hi)//2
                if distortion(q)<=lim:lo=q
                else:hi=q
        chosen=set()
        for i in (1,2,3):
            rr=[q for q,r in cache.items() if (r[i] if i==1 else r[i][0])<=lim]
            chosen.update(sorted(rr,key=lambda q:len(cache[q][0]))[:3])
        for q in sorted(chosen):
            b,m,f,d=cache[q];b=amc12.recode(b,mosaic=False)
            options=[]
            if m<=lim:options.append(b)
            if f[0]<=lim:options.append(af.wrap(b,aw,f[1],embedded))
            if d[0]<=lim:options.append(ad.wrap(b,dw,d[1],embedded))
            for z in sorted(options,key=len):
                if best is not None and len(z)>=len(best):continue
                y=decode(z)
                if mse(x,y)<=lim:
                    if x.shape[-1]==4 and not np.array_equal(x[...,3],y[...,3]):raise ValueError('alpha mismatch')
                    best=z
    if best is None:raise ValueError('quality floor not reached')
    return best

def cli():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='op',required=True)
    for op in ('encode','decode'):
        a=s.add_parser(op);a.add_argument('input',type=Path);a.add_argument('output',type=Path)
        if op=='encode':a.add_argument('--target',type=float,default=40);a.add_argument('--fixed-models',action='store_true')
    a=p.parse_args()
    if a.op=='encode':
        im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'))
        a.output.write_bytes(encode(x,a.target,not a.fixed_models))
    else:Image.fromarray(decode(a.input.read_bytes())).save(a.output)
if __name__=='__main__':cli()
