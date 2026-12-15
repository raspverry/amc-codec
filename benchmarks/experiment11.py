"""Real-file evaluation of neural lifting, including full model cost."""
import argparse,concurrent.futures as cf,hashlib,json,time
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from run import synthetic,quality,avif
from train9 import generated
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc11

GRID=(2,4,6,9,13,20,32,56)
TARGETS=(35.,40.,45.)

def one(args):
    name,x,models,out,fresh,speed=args
    points=[];selected={};streams={}
    for label,mb in models.items():
        p,lev,w=amc11.read_model(mb);latents=amc11.analysis(amc11.padded(x,lev),p,lev,amc11.OPS);seen={}
        def trial(q):
            if q in seen:return seen[q]
            stats={};t=time.perf_counter()
            b=amc11.encode(x,q,mb,stats=stats,latents=latents)
            y=amc11.decode(b);shared=amc11.to_shared(b,mb)
            r=dict(image=name,mode=label,q=q,bytes=len(b),shared_bytes=len(shared),sha256=hashlib.sha256(b).hexdigest(),shared_sha256=hashlib.sha256(shared).hexdigest(),seconds=time.perf_counter()-t,**stats,**quality(x,y))
            points.append(r);seen[q]=r
            for target in TARGETS:
                k=label,target
                if r['psnr_db']>=target and (k not in selected or r['bytes']<selected[k]['bytes']):
                    selected[k]=r;streams[k]=(b,shared)
            return r
        for q in GRID:trial(q)
        if not any(r['psnr_db']>=45 for r in seen.values()):trial(1)
        for target in TARGETS:
            ok=[q for q,r in seen.items() if r['psnr_db']>=target]
            if not ok:continue
            lo=max(ok);hi=min([q for q,r in seen.items() if q>lo and r['psnr_db']<target] or [min(255,2*lo)])
            for _ in range(2):
                if hi-lo<=1:break
                q=(lo+hi)//2;r=trial(q);lo,hi=(q,hi) if r['psnr_db']>=target else (lo,q)
    best=[]
    for (label,target),r in sorted(selected.items()):
        b,sh=streams[label,target];y=amc11.decode(b);ys=amc11.decode(sh,models[label])
        assert np.array_equal(y,ys) and len(sh)==r['shared_bytes'] and len(b)==r['bytes']
        assert quality(x,y)=={k:r[k] for k in ('psnr_db','ssim')}
        (out/f'{name}_{label}_{target:g}.amc').write_bytes(b)
        (out/f'{name}_{label}_{target:g}.shared.amc').write_bytes(sh)
        best.append(dict(r,target=target))
    av=[]
    if fresh:
        for sub in ('444','420'):
            cache={}
            def trial(q):
                if q not in cache:
                    b,y=avif(x,q,sub,speed);cache[q]=dict(image=name,mode=sub,q=q,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),**quality(x,y))
                return cache[q]
            for q in (50,65,75,85,92,96,100):trial(q)
            for target in TARGETS:
                ok=[q for q,r in cache.items() if r['psnr_db']>=target]
                if not ok:continue
                hi=min(ok);lo=max([q for q,r in cache.items() if q<hi and r['psnr_db']<target] or [0])
                while hi-lo>1:
                    q=(lo+hi)//2
                    if trial(q)['psnr_db']>=target:hi=q
                    else:lo=q
            av.extend(cache.values())
    r=dict(points=points,best=best,avif=av)
    (out/f'{name}.json').write_text(json.dumps(r,indent=2))
    print(name,[(r['mode'],r['bytes'],r['shared_bytes'],round(r['psnr_db'],2)) for r in best if r['target']==40],flush=True)
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-dir',type=Path);p.add_argument('--dataset',choices=('public','fresh'),default='fresh')
    p.add_argument('--fixed',type=Path,default=Path('out/experiment11/fixed_cond/model.bin'))
    p.add_argument('--learned',type=Path,default=Path('out/experiment11/learned_cond/model.bin'))
    p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--avif',action='store_true');p.add_argument('--speed',type=int,default=0,choices=range(11))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.input_dir is not None:images=[(f.stem,np.asarray(Image.open(f).convert('RGB'))) for f in sorted(a.input_dir.glob('*.png'))]
    elif a.dataset=='fresh':images=list(generated(111099,3,160,192))
    else:images=list(synthetic())+list(generated(931099,3,160,192))
    if not images:raise SystemExit('No images')
    models={k:amc11.load_model(getattr(a,k)) for k in ('fixed','learned')}
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        rr=list(pool.map(one,[(n,x,models,a.out,a.avif,a.speed) for n,x in images]))
    (a.out/'summary.json').write_text(json.dumps(dict(grid=GRID,targets=TARGETS,models={k:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for k,b in models.items()},avif_speed=a.speed if a.avif else None,
        points=[r for v in rr for r in v['points']],best=[r for v in rr for r in v['best']],avif=[r for v in rr for r in v['avif']]),indent=2))
if __name__=='__main__':main()
