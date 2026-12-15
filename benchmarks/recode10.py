"""Same-reconstruction entropy ablation on 40 dB selected AMC10 files."""
import argparse,json,hashlib,sys,time,concurrent.futures as cf
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc10

def one(args):
    root,out,r=args;f=root/f"{r['image']}_{r['mode']}_{r['target']:g}.amc"
    b=f.read_bytes();assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']
    t=time.perf_counter();p=amc10.recalibrate(b)
    assert len(p)<=len(b) and np.array_equal(amc10.decode(b),amc10.decode(p))
    (out/f.name).write_bytes(p)
    return dict(image=r['image'],mode=r['mode'],q=r['q'],original_bytes=len(b),new_bytes=len(p),
                sha256=hashlib.sha256(p).hexdigest(),psnr_db=r['psnr_db'],ssim=r['ssim'],seconds=time.perf_counter()-t)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    d=json.loads((a.input/'summary.json').read_text())
    r=[r for r in d['best'] if r['target']==40 and r['learned_bands']>0]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:out=list(pool.map(one,[(a.input,a.out,r0) for r0 in r]))
    (a.out/'summary.json').write_text(json.dumps(out,indent=2))
    print('recode',len(out),'wins',sum(x['new_bytes']<x['original_bytes'] for x in out),flush=True)
if __name__=='__main__':main()
