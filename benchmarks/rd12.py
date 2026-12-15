"""Actual pixel-domain adaptive-band allocation evaluation, no source upload."""
import argparse,concurrent.futures as cf,hashlib,json,time,sys
from pathlib import Path
import numpy as np
from experiment12 import load_samples
from run import quality
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc12_rd,amc12

def one(args):
    name,x,out,target=args;t=time.perf_counter();stats={}
    b=amc12_rd.encode(x,target,stats);y=amc12.decode(b);v=quality(x,y)
    assert v['psnr_db']>=target
    p=out/f'{name}.ar12';p.write_bytes(b)
    assert np.array_equal(y,amc12.decode(p.read_bytes()))
    r=dict(image=name,width=x.shape[1],height=x.shape[0],rgb_sha256=hashlib.sha256(x.tobytes()).hexdigest(),target=target,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),seconds=time.perf_counter()-t,**v,**stats)
    (out/f'{name}.json').write_text(json.dumps(r,indent=2)+'\n')
    print(name,'AR12',len(b),round(v['psnr_db'],4),'seconds',round(r['seconds'],1),flush=True)
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=('public','fresh','external'),required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=3);p.add_argument('--target',type=float,default=40);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    ims=load_samples(a.dataset)
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:r=list(pool.map(one,[(n,x,a.out,a.target) for n,x in ims]))
    (a.out/'summary.json').write_text(json.dumps(r,indent=2)+'\n')
if __name__=='__main__':main()
