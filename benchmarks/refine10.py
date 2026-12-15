"""Targeted 40 dB refinement: compete actual subband steps and entropy packets.
Search the previous scalar/hybrid q and adjacent settings with two RD weights.
This is a tuning experiment on previously evaluated inputs, not blind evaluation.
"""
import argparse,concurrent.futures as cf,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from train9 import generated
from run import quality,synthetic
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc10

def one(args):
    name,x,old,model,out=args
    selected=[r for r in old if r['image']==name and r['target']==40 and r['mode'] in ('scalar','hybrid_identity')]
    qs=sorted({min(255,max(1,r['q']+off)) for r in selected for off in (-2,0,2)})
    co=amc10.transform(x);rows=[];best=None;blob=None
    for q in qs:
        for lam in (.1,.2):
            stats={};t=time.perf_counter();b=amc10.encode(x,q,'hybrid',model,stats,co,lam,True,True);y=amc10.decode(b)
            r=dict(image=name,mode='adaptive_identity',q=q,lambda_bits=lam,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),seconds=time.perf_counter()-t,**stats,**quality(x,y));rows.append(r)
            if r['psnr_db']>=40 and (best is None or r['bytes']<best['bytes']):best=r;blob=b
    if best is not None:
        (out/f'{name}_best.amc').write_bytes(blob)
        best=dict(best,target=40.)
    (out/f'{name}.json').write_text(json.dumps(dict(points=rows,best=best),indent=2))
    print(name,best['bytes'] if best else None,best['psnr_db'] if best else None,len(rows),flush=True)
    return rows,best

def main():
    p=argparse.ArgumentParser();p.add_argument('previous',type=Path);p.add_argument('--input-dir',type=Path);p.add_argument('--fresh',action='store_true');p.add_argument('--model',type=Path,default=Path('out/experiment10/models/identity.bin'));p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=5);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.input_dir:images=[(v.stem,np.asarray(Image.open(v).convert('RGB'))) for v in sorted(a.input_dir.glob('*.png'))]
    elif a.fresh:images=list(generated(103099,3,160,192))
    else:images=list(synthetic())+list(generated(931099,3,160,192))
    old=json.loads((a.previous/'summary.json').read_text())['best'];model=amc10.load_model(a.model)
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:r=list(pool.map(one,[(n,x,old,model,a.out) for n,x in images]))
    (a.out/'summary.json').write_text(json.dumps(dict(points=[p for rr,_ in r for p in rr],best=[p for _,p in r if p is not None]),indent=2))
if __name__=='__main__':main()
