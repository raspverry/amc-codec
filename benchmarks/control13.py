"""Additional AMC12 scalar and AR12 controls on source-disjoint test files.

40 dB only. These are not learned restoration candidates; they extend the
wave-only comparator without changing the frozen AMC13 models.
"""
import argparse,concurrent.futures as cf,hashlib,json,sys,time
from pathlib import Path
from train13 import DATA,load
from run import quality
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc10,amc12,amc12_rd

def run_one(arg):
    name,x,m,out=arg;pts={};st={};co=amc10.transform(x)
    def enc(q):
        if q not in pts:
            b=amc10.encode(x,q,'scalar',co=co);y=amc10.decode(b)
            pts[q]=dict(q=q,bytes=len(b),**quality(x,y));st[q]=b
        return pts[q]
    for q in (2,4,6,9,13,18,25,36,50,72):enc(q)
    ok=[q for q,r in pts.items() if r['psnr_db']>=40]
    if not ok:enc(1);ok=[q for q,r in pts.items() if r['psnr_db']>=40]
    if ok:
        lo=max(ok);hi=min([q for q,r in pts.items() if q>lo and r['psnr_db']<40] or [min(255,lo*2)])
        while hi-lo>1:
            q=(lo+hi)//2
            if enc(q)['psnr_db']>=40:lo=q
            else:hi=q
    cand=[]
    for q in sorted([q for q,r in pts.items() if r['psnr_db']>=40],key=lambda q:pts[q]['bytes'])[:3]:
        z=amc12.recode(st[q],mosaic=False);y=amc12.decode(z);assert np.array_equal(y,amc10.decode(st[q]))
        cand.append(dict(mode='scalar',q=q,bytes=len(z),sha256=hashlib.sha256(z).hexdigest(),**quality(x,y)))
        (out/f'{name}_scalar_{q}.amc').write_bytes(z)
    trace={};b=amc12_rd.encode(x,40,stats=trace);z=amc12_rd.recode(b);y=amc12_rd.decode(z);assert np.array_equal(y,amc12_rd.decode(b))
    r=dict(mode='AR12-parent',bytes=len(z),sha256=hashlib.sha256(z).hexdigest(),**quality(x,y))
    assert r['psnr_db']>=40
    (out/f'{name}_parent.ar12').write_bytes(z);cand.append(r)
    result=dict(image=name,manifest=m,scalar_grid=list(pts.values()),candidates=cand,selected=min(cand,key=lambda x:x['bytes']),ar12_trace=trace)
    (out/f'{name}.json').write_text(json.dumps(result,indent=2)+'\n')
    print(name,result['selected'],flush=True);return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--workers',type=int,default=3);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    args=[]
    for name,sha in DATA['test'].items():
        x,m=load(a.data,name,sha);args.append((Path(name).stem,x,m,a.out))
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:res=list(pool.map(run_one,args))
    (a.out/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':main()
