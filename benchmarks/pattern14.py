"""Exact joint ternary/sign-pattern packet test on actual AR12 streams."""
import argparse,concurrent.futures as cf,hashlib,json,sys
from pathlib import Path
import numpy as np
from data14 import load
from experiment12 import load_samples
from run import quality
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc14_pattern as ap,amc12_rd as ar

def one(arg):
    name,x,manifest,group,p,out=arg
    old=p.read_bytes()
    # Parent-conditioned AR12 is the primary exact-symbol competitor.
    if old[:4]!=b'AR12':raise ValueError('source format')
    y=ar.decode(old); stats={};b=ap.recode(old,stats);z=ap.decode(b)
    assert np.array_equal(y,z) and len(b)<=len(old)
    d=dict(image=name,group=group,manifest=manifest,old_bytes=len(old),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),old_sha256=hashlib.sha256(old).hexdigest(),reconstruction_sha256=hashlib.sha256(z.tobytes()).hexdigest(),**quality(x,z),trace=stats)
    (out/f'{name}.ap14').write_bytes(b);(out/f'{name}.json').write_text(json.dumps(d,indent=2)+'\n')
    print(name,len(old),'->',len(b),stats,flush=True);return d

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--external-base',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    args=[(n,x,m,'kodak-source-disjoint',a.baseline/f'{n}_parent.ar12',a.out) for n,x,m in load(a.data,'test',384)]
    if a.external_base:
        prior=json.loads((Path(__file__).parent/'public_reference/experiment12_summary_2026-12-15.json').read_text())
        records={r['image']:r for r in prior['datasets']['external']['records']}
        for n,x in load_samples('external'):
            sha=hashlib.sha256(x.tobytes()).hexdigest();assert sha==records[n]['rgb_sha256']
            m=dict(name=n,rgb_sha256=sha,shape=list(x.shape))
            args.append((n,x,m,'reused-v12',a.external_base/f'{n}.ar12',a.out))
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:res=list(pool.map(one,args))
    (a.out/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
