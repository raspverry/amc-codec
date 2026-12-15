"""AMC12 actual-file, same-reconstruction recoding and AVIF comparison.

Search baseline quality parameters first; recode the best *three* eligible
files of each baseline mode at each quality floor. Full file bytes always count.
No private image or external source input is published.
"""
import argparse,concurrent.futures as cf,hashlib,io,json,math,time,sys
from pathlib import Path
from PIL import Image
import numpy as np
from run import synthetic,quality,avif
from train9 import generated
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc5,amc10,amc11,amc12

MODES=('wave_mix','wave_mix_420','wave_adapt','wave_adapt_420','wave_guide420','scalar','neural_fixed','neural_learned')
TARGETS=(35.,40.,45.)
GRID=(2,4,6,9,13,20,32,56,100)
REFS=Path(__file__).resolve().parents[1]/'benchmarks/public_reference'

def load_samples(kind):
    if kind=='public':return list(synthetic())+list(generated(931099,3,160,192))
    if kind=='fresh':return list(generated(121099,3,192,256))
    if kind=='external':
        import matplotlib,sklearn
        paths=[Path(matplotlib.get_data_path())/'sample_data'/f for f in ('grace_hopper.jpg','Minduka_Present_Blue_Pack.png')]
        paths += [Path(sklearn.__file__).parent/'datasets/images'/f for f in ('china.jpg','flower.jpg')]
        imgs=[]
        for p in paths:
            with Image.open(p) as im:
                im=im.convert('RGB');im.thumbnail((384,384),Image.Resampling.LANCZOS);imgs.append((p.stem,np.array(im)))
        return imgs
    raise ValueError(kind)

def measure(n,x,y,b,mode,q,seconds,**kw):
    return dict(image=n,mode=mode,q=q,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),seconds=seconds,**quality(x,y),**kw)

def run_one(args):
    name,x,models,out,speed,modes,targets=args
    points=[];recode=[];av=[];baseline_best=[];recoded_best=[];selected_av=[]
    co=amc10.transform(x);latents={}
    for key,mb in models.items():
        p,lev,w=amc11.read_model(mb);latents[key]=amc11.analysis(amc11.padded(x,lev),p,lev,amc11.OPS)
    for mode in modes:
        cache={};streams={}
        def trial(q):
            if q not in cache:
                t=time.perf_counter()
                if mode.startswith('neural'):
                    key=mode.split('_')[1];b=amc11.encode(x,q,models[key],latents=latents[key]);y=amc11.decode(b)
                elif mode=='scalar':b=amc10.encode(x,q,'scalar',co=co);y=amc10.decode(b)
                else:b=amc5.encode(x,q,mode);y=amc5.decode(b)
                cache[q]=measure(name,x,y,b,mode,q,time.perf_counter()-t);streams[q]=b
            return cache[q]
        for q in GRID:trial(q)
        for target in targets:
            ok=[q for q,v in cache.items() if v['psnr_db']>=target]
            if not ok:trial(1);ok=[q for q,v in cache.items() if v['psnr_db']>=target]
            if not ok:continue
            lo=max(ok);hi=min([q for q,v in cache.items() if q>lo and v['psnr_db']<target] or [min(255,2*lo)])
            while hi-lo>1:
                q=(lo+hi)//2
                if trial(q)['psnr_db']>=target:lo=q
                else:hi=q
        points.extend(cache.values());todo=set()
        for target in targets:
            rr=sorted([v for v in cache.values() if v['psnr_db']>=target],key=lambda v:v['bytes'])[:3]
            if rr:baseline_best.append(dict(rr[0],target=target));todo.update(v['q'] for v in rr)
        rr2=[]
        for q in sorted(todo):
            b=streams[q];t=time.perf_counter();stats={};new=amc12.recode(b,stats=stats,mosaic=False);y0=amc12.decode(b);y=amc12.decode(new)
            assert np.array_equal(y0,y) and len(new)<=len(b)
            r=measure(name,x,y,new,mode,q,time.perf_counter()-t,old_bytes=len(b),old_sha256=cache[q]['sha256'],magic=new[:4].decode(),**stats)
            assert r['psnr_db']==cache[q]['psnr_db'] and r['ssim']==cache[q]['ssim']
            rr2.append(r);recode.append(r);(out/f'{name}_{mode}_{q}.amc').write_bytes(new)
        for target in targets:
            rr=[v for v in rr2 if v['psnr_db']>=target]
            if rr:recoded_best.append(dict(min(rr,key=lambda v:v['bytes']),target=target))
    for sub in ('444','420'):
        cache={};streams={}
        def trial(q):
            if q not in cache:
                t=time.perf_counter();b,y=avif(x,q,sub,speed)
                cache[q]=measure(name,x,y,b,sub,q,time.perf_counter()-t);streams[q]=b
            return cache[q]
        for q in (50,65,75,85,92,96,100):trial(q)
        for target in targets:
            ok=[q for q,v in cache.items() if v['psnr_db']>=target]
            if not ok:continue
            hi=min(ok);lo=max([q for q,v in cache.items() if q<hi and v['psnr_db']<target] or [0])
            while hi-lo>1:
                q=(hi+lo)//2
                if trial(q)['psnr_db']>=target:hi=q
                else:lo=q
        av.extend(cache.values())
        for target in targets:
            rr=[v for v in cache.values() if v['psnr_db']>=target]
            if rr:
                v=min(rr,key=lambda z:z['bytes']);b=streams[v['q']]
                assert len(b)==v['bytes'] and quality(x,np.asarray(Image.open(io.BytesIO(b)).convert('RGB')))=={k:v[k] for k in ('psnr_db','ssim')}
                (out/f'{name}_{sub}_{target:g}.avif').write_bytes(b);selected_av.append(dict(v,target=target))
    r=dict(image=name,height=x.shape[0],width=x.shape[1],rgb_sha256=hashlib.sha256(x.tobytes()).hexdigest(),points=points,recode=recode,avif=av,baseline_best=baseline_best,recoded_best=recoded_best,selected_avif=selected_av)
    (out/f'{name}.json').write_text(json.dumps(r,indent=2)+'\n')
    def best(seq):return min([v['bytes'] for v in seq if v['target']==40] or [None])
    print(name,'40dB old/new/AVIF',best(baseline_best),best(recoded_best),best(selected_av),'recodes',len(recode),'wins',sum(v['bytes']<v['old_bytes'] for v in recode),flush=True)
    return r

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['public','fresh','external'],default='fresh');p.add_argument('--input-dir',type=Path);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--speed',type=int,default=0,choices=range(11));p.add_argument('--workers',type=int,default=4)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES);p.add_argument('--targets',nargs='+',type=float,default=TARGETS)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    images=load_samples(a.dataset) if a.input_dir is None else [(f.stem,np.asarray(Image.open(f).convert('RGB'))) for f in sorted(a.input_dir.iterdir()) if f.suffix.lower() in ('.png','.jpg','.jpeg','.webp','.tif','.tiff')]
    if not images:raise ValueError('no images')
    models={k:amc11.load_model(REFS/f'amc11_{k}_model_2026-12-15.json') for k in ('fixed','learned')}
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:rr=list(pool.map(run_one,[(n,x,models,a.out,a.speed,a.modes,a.targets) for n,x in images]))
    (a.out/'summary.json').write_text(json.dumps(dict(dataset=a.dataset if a.input_dir is None else 'local',speed=a.speed,modes=a.modes,targets=a.targets,grid=GRID,images=rr),indent=2)+'\n')
if __name__=='__main__':main()
