"""Second-pass same-symbol region competition on first-pass winning modes."""
import argparse,concurrent.futures as cf,hashlib,json,time,sys
from pathlib import Path
import numpy as np
from experiment12 import load_samples
from run import quality
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc12

def one(args):
    src,out,im=args;r=[]
    x=im[1];d=json.loads((src/f'{im[0]}.json').read_text())
    assert d['rgb_sha256']==hashlib.sha256(x.tobytes()).hexdigest()
    for v in d['recoded_best']:
        f=src/f"{v['image']}_{v['mode']}_{v['q']}.amc"
        b=f.read_bytes();assert len(b)==v['bytes'] and hashlib.sha256(b).hexdigest()==v['sha256']
        t=time.perf_counter();stats={};z=amc12.recode(b,stats=stats,mosaic=True)
        y=amc12.decode(z);assert len(z)<=len(b) and np.array_equal(amc12.decode(b),y)
        m=quality(x,y);assert m=={k:v[k] for k in ('psnr_db','ssim')}
        (out/f.name).write_bytes(z)
        r.append(dict(image=v['image'],mode=v['mode'],q=v['q'],target=v['target'],base_bytes=v['old_bytes'],
                      first_bytes=len(b),bytes=len(z),first_sha256=v['sha256'],sha256=hashlib.sha256(z).hexdigest(),magic=z[:4].decode(),seconds=time.perf_counter()-t,**m,**stats))
    print(im[0],'region trials',len(r),'wins',sum(v['bytes']<v['first_bytes'] for v in r),flush=True)
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('src',type=Path);p.add_argument('--dataset',choices=('public','fresh','external'),required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    ims=load_samples(a.dataset)
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:r=list(pool.map(one,[(a.src,a.out,im) for im in ims]))
    (a.out/'summary.json').write_text(json.dumps([v for z in r for v in z],indent=2)+'\n')
if __name__=='__main__':main()
