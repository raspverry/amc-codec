"""Actual AMC9 base/detail streams; full per-image model bytes are always charged."""
import argparse
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import sys,time
import numpy as np
from PIL import Image
from run import quality,synthetic,avif
from train9 import generated
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc9

BASE_Q=(3,6)
DETAIL_Q=(1,2,4,6,9,13,20)
TARGETS=(35.,40.,45.)


def one(args):
    name,x,model_bytes,out,fresh_avif,speed,modes=args
    model=amc9.deserialize_model(model_bytes)
    rows=[];selected={};streams={}
    for bq in BASE_Q:
        base,L,d=amc9.encode_base(x,bq)
        for mode in modes:
            pred=amc9.predict(L,mode,model if mode=='learned' else None)
            seen={}
            def trial(q):
                if q in seen:return seen[q]
                t=time.perf_counter()
                k=amc9.quantize(d,pred,q)
                data=amc9.detail_packet(k,L,q)
                b=amc9.assemble(x,base,mode,bq,q,model_bytes,data)
                y=amc9.decode(b)
                expected=amc9.unlift(L,amc9.restore(k,pred,q),*x.shape[:2])
                assert np.array_equal(y,expected)
                r=dict(image=name,mode=mode,base_q=bq,q=q,bytes=len(b),base_bytes=len(base),
                       model_bytes=len(model_bytes) if mode=='learned' else 0,detail_bytes=len(data),
                       detail_tag=data[0],seconds=time.perf_counter()-t,
                       sha256=hashlib.sha256(b).hexdigest(),**quality(x,y))
                rows.append(r);seen[q]=r
                for target in TARGETS:
                    key=(mode,target)
                    if r['psnr_db']>=target and (key not in selected or r['bytes']<selected[key]['bytes']):
                        selected[key]=r;streams[key]=b
                return r
            for q in DETAIL_Q:trial(q)
            # One refinement between known passing and failing q at 40 dB.
            ok=[q for q,r in seen.items() if r['psnr_db']>=40]
            if ok:
                lo=max(ok);hi=min([q for q,r in seen.items() if q>lo and r['psnr_db']<40] or [lo])
                if hi-lo>1:trial((lo+hi)//2)
    best=[]
    for (mode,t),r in sorted(selected.items()):
        b=streams[mode,t]
        assert len(b)==r['bytes']
        y=amc9.decode(b)
        assert quality(x,y)=={k:r[k] for k in ('psnr_db','ssim')}
        (out/f'{name}_{mode}_{t:g}.amc').write_bytes(b)
        best.append(dict(r,target=t))
    points=[]
    if fresh_avif:
        for sub in ('444','420'):
            cache={}
            def trial(q):
                if q not in cache:
                    b,y=avif(x,q,sub,speed)
                    cache[q]=dict(image=name,mode=sub,q=q,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),**quality(x,y))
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
            points.extend(cache.values())
    payload=dict(points=rows,best=best,avif=points)
    (out/f'{name}.json').write_text(json.dumps(payload,indent=2))
    print(name,[(r['mode'],r['bytes'],round(r['psnr_db'],2)) for r in best if r['target']==40],flush=True)
    return payload


def main():
    p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path);p.add_argument('--model',type=Path,default=Path('out/experiment9/model.bin'));p.add_argument('--out',type=Path,default=Path('out/experiment9/dev'));p.add_argument('--workers',type=int,default=5);p.add_argument('--avif',action='store_true');p.add_argument('--speed',type=int,default=0,choices=range(11));p.add_argument('--public',action='store_true');p.add_argument('--modes',nargs='+',choices=amc9.MODES,default=amc9.MODES)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.input_dir is not None:
        images=[(p.stem,np.asarray(Image.open(p).convert('RGB'))) for p in sorted(a.input_dir.glob('*.png'))]
    else:
        images=list(synthetic())
        if a.public:images+=list(generated(931099,3,160,192))
    if not images:raise SystemExit('No inputs')
    mb=amc9.load_model(a.model)
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        res=list(pool.map(one,[(n,x,mb,a.out,a.avif,a.speed,a.modes) for n,x in images]))
    (a.out/'summary.json').write_text(json.dumps(dict(base_q=BASE_Q,detail_q=DETAIL_Q,targets=TARGETS,
        modes=a.modes,model_bytes=len(mb),model_sha256=hashlib.sha256(mb).hexdigest(),avif_speed=a.speed if a.avif else None,
        points=[r for v in res for r in v['points']],best=[r for v in res for r in v['best']],avif=[r for v in res for r in v['avif']]),indent=2))
if __name__=='__main__':main()
