"""Evaluate AMC8 spatial vs root-only at multiple RGB PSNR floors.

By default generate the public deterministic synthetic images. Local source
names, images, streams and per-image results stay in the ignored out/ folder.
"""
import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from run import synthetic, quality, avif

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc8


def one(args):
    name,x,out,depth,side,compare_avif,speed=args
    t=time.perf_counter()
    root,front=amc8.search(x,depth=depth,min_side=side)
    # Union with unsplit frontier makes the fallback explicit despite cap.
    front=amc8.pareto(root+front,None)
    search_seconds=time.perf_counter()-t
    rows=[]
    for threshold in (35.,40.,45.):
        for mode,f in [('root',root),('spatial',front)]:
            p=amc8.select(f,threshold,x.size)
            b=amc8.wrap(x,p)
            t=time.perf_counter()
            y=amc8.decode(b)
            seconds=time.perf_counter()-t
            assert amc8.sse(x,y)==p.sse
            assert amc8.psnr(p.sse,x.size)>=threshold
            r=dict(image=name,target=threshold,mode=mode,bytes=len(b),
                   leaves=p.leaves,min_leaf_psnr=min(100.,p.min_psnr),
                   search_seconds=search_seconds,decode_seconds=seconds,
                   sha256=hashlib.sha256(b).hexdigest(),**quality(x,y))
            rows.append(r)
            (out/f'{name}_{mode}_{threshold:g}.amc').write_bytes(b)
    avif_points=[]
    if compare_avif:
        for sub in ('444','420'):
            points={}
            def trial(q):
                if q not in points:
                    b,y=avif(x,q,sub,speed)
                    points[q]=dict(image=name,mode=sub,q=q,bytes=len(b),
                                   sha256=hashlib.sha256(b).hexdigest(),**quality(x,y))
                return points[q]
            for q in (60,75,85,92,96,100):
                trial(q)
            for threshold in (35.,40.,45.):
                ok=[q for q,p in points.items() if p['psnr_db']>=threshold]
                if not ok:
                    continue
                hi=min(ok)
                lo=max([q for q,p in points.items() if q<hi and p['psnr_db']<threshold] or [0])
                while hi-lo>1:
                    q=(lo+hi)//2
                    if trial(q)['psnr_db']>=threshold:hi=q
                    else:lo=q
            avif_points.extend(points.values())
    (out/f'{name}.json').write_text(json.dumps(dict(amc=rows,avif=avif_points),indent=2))
    print(name,[(p['mode'],p['bytes'],p['leaves']) for p in rows if p['target']==40],
          round(search_seconds,1),flush=True)
    return rows,avif_points


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input-dir',type=Path)
    p.add_argument('--out',type=Path,default=Path('out/experiment8'))
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--depth',type=int,default=2)
    p.add_argument('--min-side',type=int,default=80)
    p.add_argument('--avif',action='store_true')
    p.add_argument('--speed',type=int,default=0,choices=range(11))
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    images=list(synthetic()) if a.input_dir is None else [
        (f.stem,np.asarray(Image.open(f).convert('RGB'))) for f in sorted(a.input_dir.glob('*.png'))]
    if not images:raise SystemExit('No images')
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        results=list(pool.map(one,[(n,x,a.out,a.depth,a.min_side,a.avif,a.speed) for n,x in images]))
    (a.out/'summary.json').write_text(json.dumps(dict(
        depth=a.depth,min_side=a.min_side,q_values=amc8.QUICK_Q,
        modes=[m for _,m in amc8.MODES],local_floor=35,frontier_cap=64,
        avif_speed=a.speed if a.avif else None,
        amc=[r for rr,_ in results for r in rr],avif=[r for _,rr in results for r in rr]),indent=2))


if __name__=='__main__':
    main()
