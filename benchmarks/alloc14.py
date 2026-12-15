"""Quarter-unit independent color-step allocation, full-file 40 dB evaluation."""
import argparse,concurrent.futures as cf,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from data14 import load
from experiment12 import load_samples
from run import quality
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc14_alloc as aq,amc12_rd as ar

def one(arg):
    n,x,m,group,p,out=arg;t=time.perf_counter();b=p.read_bytes();base=ar.recode(b);s={};z=aq.refine(x,b,40,s);y=aq.decode(z)
    v=dict(image=n,group=group,manifest=m,old_bytes=len(base),bytes=len(z),sha256=hashlib.sha256(z).hexdigest(),old_sha256=hashlib.sha256(base).hexdigest(),seconds=time.perf_counter()-t,**quality(x,y),trace=s)
    assert v['psnr_db']>=40
    (out/f'{n}.aq14').write_bytes(z);(out/f'{n}.json').write_text(json.dumps(v,indent=2)+'\n');print(n,len(base),'->',len(z),'steps',s['anisotropic_bands'],'elapsed',round(v['seconds'],1),flush=True);return v

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--external-base',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    args=[(n,x,m,'kodak-source-disjoint',a.baseline/f'{n}_original.ar12',a.out) for n,x,m in load(a.data,'test',384)]
    if a.external_base:
        prior=json.loads((Path(__file__).parent/'public_reference/experiment12_summary_2026-12-15.json').read_text());records={r['image']:r for r in prior['datasets']['external']['records']}
        for n,x in load_samples('external'):
            sha=hashlib.sha256(x.tobytes()).hexdigest();assert sha==records[n]['rgb_sha256'];m=dict(name=n,rgb_sha256=sha,shape=list(x.shape))
            args.append((n,x,m,'reused-v12',a.external_base/f'{n}.ar12',a.out))
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:rs=list(pool.map(one,args))
    (a.out/'summary.json').write_text(json.dumps(rs,indent=2)+'\n')
if __name__=='__main__':main()
