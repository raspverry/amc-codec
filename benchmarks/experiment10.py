"""AMC10 full-file rate-distortion and same-family ablations."""
import argparse,concurrent.futures as cf,hashlib,json,time
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from run import synthetic,quality,avif
from train9 import generated
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc10

GRID=(3,5,8,12,18,28,48,80)
TARGETS=(35.,40.,45.)
LABELS=('scalar','identity','learned','hybrid_identity','hybrid_learned')


def one(args):
    name,x,models,out,fresh,speed,labels=args
    co=amc10.transform(x);points=[];selected={};streams={}
    for label in labels:
        mode=label if not label.startswith('hybrid_') else 'hybrid'
        mb=None if label=='scalar' else models[label.split('_')[-1]]
        seen={}
        def trial(q):
            if q in seen:return seen[q]
            stats={};t=time.perf_counter();b=amc10.encode(x,q,mode,mb,stats,co=co);y=amc10.decode(b)
            r=dict(image=name,mode=label,q=q,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),seconds=time.perf_counter()-t,**stats,**quality(x,y))
            points.append(r);seen[q]=r
            for target in TARGETS:
                k=label,target
                if r['psnr_db']>=target and (k not in selected or r['bytes']<selected[k]['bytes']):
                    selected[k]=r;streams[k]=b
            return r
        for q in GRID:trial(q)
        ok=[q for q,r in seen.items() if r['psnr_db']>=40]
        if not ok:trial(1)
        else:
            lo=max(ok);hi=min([q for q,r in seen.items() if q>lo and r['psnr_db']<40] or [min(255,2*lo)])
            for _ in range(2):
                if hi-lo<=1:break
                q=(lo+hi)//2;r=trial(q);lo,hi=(q,hi) if r['psnr_db']>=40 else (lo,q)
    best=[]
    for (label,target),r in sorted(selected.items()):
        b=streams[label,target];assert len(b)==r['bytes']
        assert quality(x,amc10.decode(b))=={k:r[k] for k in ('psnr_db','ssim')}
        (out/f'{name}_{label}_{target:g}.amc').write_bytes(b);best.append(dict(r,target=target))
    av=[]
    if fresh:
        for sub in ('444','420'):
            cache={}
            def trial(q):
                if q not in cache:
                    b,y=avif(x,q,sub,speed);cache[q]=dict(image=name,mode=sub,q=q,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),**quality(x,y))
                return cache[q]
            for q in (50,65,75,85,92,96,100):trial(q)
            for t in TARGETS:
                ok=[q for q,r in cache.items() if r['psnr_db']>=t]
                if not ok:continue
                hi=min(ok);lo=max([q for q,r in cache.items() if q<hi and r['psnr_db']<t] or [0])
                while hi-lo>1:
                    q=(lo+hi)//2
                    if trial(q)['psnr_db']>=t:hi=q
                    else:lo=q
            av.extend(cache.values())
    r=dict(points=points,best=best,avif=av)
    (out/f'{name}.json').write_text(json.dumps(r,indent=2))
    print(name,[(r['mode'],r['bytes'],round(r['psnr_db'],2),r['learned_bands'],r['static_bands']) for r in best if r['target']==40],flush=True)
    return r


def main():
    p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path);p.add_argument('--dataset',choices=('public','fresh'),default='public')
    p.add_argument('--identity',type=Path,default=Path('out/experiment10/models/identity.bin'));p.add_argument('--learned',type=Path,default=Path('out/experiment10/models/learned.bin'))
    p.add_argument('--out',type=Path,default=Path('out/experiment10/dev'));p.add_argument('--workers',type=int,default=5);p.add_argument('--avif',action='store_true');p.add_argument('--speed',type=int,default=0,choices=range(11));p.add_argument('--labels',nargs='+',choices=LABELS,default=LABELS)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.input_dir is not None:
        images=[(f.stem,np.asarray(Image.open(f).convert('RGB'))) for f in sorted(a.input_dir.glob('*.png'))]
    elif a.dataset=='fresh':
        images=list(generated(103099,3,160,192))
    else:
        images=list(synthetic())+list(generated(931099,3,160,192))
    if not images:raise SystemExit('No images')
    models={k:amc10.load_model(getattr(a,k)) for k in ('identity','learned')}
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        rr=list(pool.map(one,[(n,x,models,a.out,a.avif,a.speed,a.labels) for n,x in images]))
    (a.out/'summary.json').write_text(json.dumps(dict(grid=GRID,targets=TARGETS,labels=a.labels,models={k:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for k,b in models.items()},avif_speed=a.speed if a.avif else None,
        points=[r for v in rr for r in v['points']],best=[r for v in rr for r in v['best']],avif=[r for v in rr for r in v['avif']]),indent=2))
if __name__=='__main__':main()
