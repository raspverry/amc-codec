"""Four untouched Kodak sources (384px thumbnails), actual AVIF and AR12 controls."""
import argparse,concurrent.futures as cf,hashlib,json,sys
from pathlib import Path
import numpy as np
from data14 import load
from run import quality,avif
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc12_rd,amc10,amc12,amc5

def measure(x,b,y,**kw):
    return dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),**quality(x,y),**kw)

def avif_one(arg):
    n,x,m,out=arg;rows=[];choice=[]
    for sub in ('444','420'):
        r={};blobs={}
        def trial(q):
            if q not in r:
                b,y=avif(x,q,sub,0);r[q]=measure(x,b,y,q=q,subsampling=sub);blobs[q]=b
            return r[q]
        for q in (50,65,75,85,92,96,100):trial(q)
        ok=[q for q,v in r.items() if v['psnr_db']>=40]
        if ok:
            hi=min(ok);lo=max([q for q,v in r.items() if q<hi and v['psnr_db']<40] or [0])
            while hi-lo>1:
                q=(lo+hi)//2
                if trial(q)['psnr_db']>=40:hi=q
                else:lo=q
            b=min([v for v in r.values() if v['psnr_db']>=40],key=lambda z:z['bytes']);choice.append(b);(out/f'{n}_{sub}.avif').write_bytes(blobs[b['q']])
        rows+=list(r.values())
    v=dict(image=n,manifest=m,settings=rows,selected=min(choice,key=lambda z:z['bytes'],default=None))
    (out/f'{n}_avif.json').write_text(json.dumps(v,indent=2)+'\n');print(n,'AVIF',v['selected'],flush=True);return v

def amc_one(arg):
    n,x,m,out=arg;stats={};b=amc12_rd.encode(x,40,stats=stats);p=amc12_rd.recode(b);y=amc12_rd.decode(p);assert np.array_equal(y,amc12_rd.decode(b));r=measure(x,p,y,mode='AR12-parent');assert r['psnr_db']>=40
    (out/f'{n}_original.ar12').write_bytes(b);(out/f'{n}_parent.ar12').write_bytes(p)
    # Restricted strong historical family controls at equal floor.
    pts=[];selected=[r];co=amc10.transform(x)
    for mode in ('scalar','wave_mix','wave_adapt','wave_mix_420'):
        cache={};streams={}
        def trial(q):
            if q not in cache:
                z=amc10.encode(x,q,'scalar',co=co) if mode=='scalar' else amc5.encode(x,q,mode)
                yy=amc10.decode(z) if mode=='scalar' else amc5.decode(z)
                cache[q]=measure(x,z,yy,mode=mode,q=q);streams[q]=z
            return cache[q]
        for q in (2,4,6,9,13,18,25,36,50):trial(q)
        ok=[q for q,v in cache.items() if v['psnr_db']>=40]
        if not ok:trial(1);ok=[q for q,v in cache.items() if v['psnr_db']>=40]
        if ok:
            lo=max(ok);hi=min([q for q,v in cache.items() if q>lo and v['psnr_db']<40] or [min(255,lo*2)])
            while hi-lo>1:
                q=(lo+hi)//2
                if trial(q)['psnr_db']>=40:lo=q
                else:hi=q
            for v in sorted([z for z in cache.values() if z['psnr_db']>=40],key=lambda z:z['bytes'])[:3]:
                z=amc12.recode(streams[v['q']],mosaic=False);yy=amc12.decode(z);assert abs(quality(x,yy)['psnr_db']-v['psnr_db'])<1e-10
                r2=measure(x,z,yy,mode=mode,q=v['q']);selected.append(r2);(out/f'{n}_{mode}_{v["q"]}.amc').write_bytes(z)
        pts+=list(cache.values())
    v=dict(image=n,manifest=m,ar12_original=measure(x,b,amc12_rd.decode(b),mode='AR12'),ar12_parent=r,ar12_trace=stats,settings=pts,candidates=selected,selected=min(selected,key=lambda z:z['bytes']))
    (out/f'{n}_amc.json').write_text(json.dumps(v,indent=2)+'\n');print(n,'AMC12',v['selected'],flush=True);return v

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--kind',choices=('avif','amc'),required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    args=[(n,x,m,a.out) for n,x,m in load(a.data,'test',384)]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:rs=list(pool.map(avif_one if a.kind=='avif' else amc_one,args))
    (a.out/f'{a.kind}_summary.json').write_text(json.dumps(rs,indent=2)+'\n')
if __name__=='__main__':main()
