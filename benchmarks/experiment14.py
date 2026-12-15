"""AV14 real-file learned-vs-analytic ablation and prior-family comparison.

Four Kodak thumbnails untouched by model training, plus prior external inputs
with hash-matched published AVIF/AMC12 records. All chosen files are decoded.
"""
import argparse,concurrent.futures as cf,hashlib,json,sys,time
from pathlib import Path
import numpy as np
from data14 import load
from run import quality
from experiment12 import load_samples
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc14 as av,amc12_rd as ar

def measure(x,b,y,**kw):
    return dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),**quality(x,y),**kw)

def read_base(p):
    # AMC12 baseline may be produced by a separate running process. The
    # caller selects complete files only. Failure is not a benchmark result.
    if not p.is_file():raise FileNotFoundError(str(p))
    b=p.read_bytes();ar.decode(b);return b

def one(arg):
    n,x,manifest,group,p,out,model,fixed,mixed=arg;start=time.perf_counter();out.mkdir(exist_ok=True,parents=True)
    b=read_base(p);r=ar.recode(b);y=ar.decode(r);assert np.array_equal(y,ar.decode(b))
    original=measure(x,b,y,mode='AR12');parent=measure(x,r,y,mode='AR12-parent')
    assert parent['psnr_db']>=40
    v=dict(image=n,group=group,manifest=manifest,ar12_original=original,ar12_parent=parent)
    for key,m in [('learned',model),('analytic',fixed)]:
        trace={};s=time.perf_counter();z=av.refine(x,b,40,m,False,trace,mixed=mixed);yy=av.decode(z,m);e=av.reframe(z,m,True);ye=av.decode(e);assert np.array_equal(yy,ye)
        f=measure(x,z,yy,mode=key+'-fixed',seconds=time.perf_counter()-s);ee=measure(x,e,ye,mode=key+'-embedded')
        assert f['psnr_db']>=40 and ee['psnr_db']>=40 and f['psnr_db']==ee['psnr_db']
        (out/f'{n}_{key}_fixed.av14').write_bytes(z);(out/f'{n}_{key}_embedded.av14').write_bytes(e)
        v[key]=dict(fixed=f,embedded=ee,trace=trace,model_sha256=av.model_hash(m).hex())
    (out/f'{n}.json').write_text(json.dumps(v,indent=2)+'\n')
    print(n,group,'AR12',len(r),'learned fixed/embedded',v['learned']['fixed']['bytes'],v['learned']['embedded']['bytes'],'analytic',v['analytic']['fixed']['bytes'], 'VQ bands',v['learned']['trace']['selected_vq_bands'],'elapsed',round(time.perf_counter()-start,1),flush=True)
    return v

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--model',type=Path,required=True);p.add_argument('--analytic-model',type=Path,required=True);p.add_argument('--external-base',type=Path);p.add_argument('--workers',type=int,default=4);p.add_argument('--names',nargs='+');p.add_argument('--all-vector-only',action='store_true');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    m=av.load_model(a.model);f=av.load_model(a.analytic_model);arg=[]
    for n,x,z in load(a.data,'test',384):
        if not a.names or n in a.names:arg.append((n,x,z,'kodak-source-disjoint',a.baseline/f'{n}_original.ar12',a.out,m,f,not a.all_vector_only))
    if a.external_base:
        prior=json.loads((Path(__file__).parent/'public_reference/experiment12_summary_2026-12-15.json').read_text())
        records={r['image']:r for r in prior['datasets']['external']['records']}
        for n,x in load_samples('external'):
            if a.names and n not in a.names:continue
            sha=hashlib.sha256(x.tobytes()).hexdigest();assert sha==records[n]['rgb_sha256']
            z=dict(name=n,rgb_sha256=sha,shape=list(x.shape))
            arg.append((n,x,z,'reused-v12',a.external_base/f'{n}.ar12',a.out,m,f,not a.all_vector_only))
    if not arg:raise ValueError('no images')
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:res=list(pool.map(one,arg))
    (a.out/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
