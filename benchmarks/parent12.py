"""Actual same-reconstruction parent-context recoding of selected AR12 files."""
import argparse,concurrent.futures as cf,hashlib,json,time,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc12_rd

def one(args):
    root,out,r=args;b=(root/f"{r['image']}.ar12").read_bytes()
    assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']
    t=time.perf_counter();s={};z=amc12_rd.recode(b,s)
    assert len(z)<=len(b) and np.array_equal(amc12_rd.decode(z),amc12_rd.decode(b))
    (out/f"{r['image']}.ar12").write_bytes(z)
    v=dict(image=r['image'],bytes=len(z),old_bytes=len(b),sha256=hashlib.sha256(z).hexdigest(),old_sha256=r['sha256'],psnr_db=r['psnr_db'],ssim=r['ssim'],seconds=time.perf_counter()-t,**s)
    print(v['image'],v['old_bytes'],v['bytes'],flush=True);return v

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=3);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rr=json.loads((a.root/'summary.json').read_text())
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:res=list(pool.map(one,[(a.root,a.out,r) for r in rr]))
    (a.out/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
