"""AF13 evaluation: real file sizes, source-disjoint test and reused controls.

Quantizer grid plus threshold refinement. Candidate reconstruction strength
competes on true RGB MSE; model and all framing bytes are counted. Identical
candidate base streams are used for base and enhanced modes.
"""
import argparse,concurrent.futures as cf,hashlib,io,json,math,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from run import quality,avif
from experiment12 import load_samples
from train13 import DATA,load
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc5,amc12,amc13,amc13_latent
TARGETS=(35.,40.,45.)
GRID=(2,4,6,9,13,18,25,36,50,72)
MODES=('wave_mix','wave_adapt','wave_mix_420')
AVGRID=(45,60,70,80,85,90,94,97,100)

def psnr(x,y):
    e=np.mean((x.astype(np.float64)-y)**2)
    return min(100.,10*math.log10(65025/e)) if e else 100.

def measure(x,y,b,**kw):
    return dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),**quality(x,y),**kw)

def run_one(arg):
    name,x,w,group,manifest,out,speed,family,reuse=arg
    mod=amc13 if family=='af' else amc13_latent
    out=out/name;out.mkdir(parents=True,exist_ok=True)
    allrows=[];pairs=[];avrows=[];selected=[];candidates={'base':[],'fixed':[],'embedded':[]}
    for mode in MODES:
        cache={};streams={}
        def enc(q):
            if q not in cache:
                b=amc5.encode(x,q,mode);y=amc5.decode(b)
                p=psnr(x,y)
                if family=='af':
                    pred=amc13.predict_numerator(y,q,w);trial=[(psnr(x,amc13.apply_prediction(y,q,pred,s)),s) for s in mod.STRENGTHS]
                else:trial=[(psnr(x,mod.synthesis(b,w,s)),s) for s in mod.STRENGTHS]
                p1,s=max(trial,key=lambda a:(a[0],-abs(a[1]-4)))
                cache[q]=dict(mode=mode,q=q,base_psnr=p,af_psnr=p1,strength=s,old_bytes=len(b),strength_psnr={str(k):v for v,k in trial})
                streams[q]=b
            return cache[q]
        for q in GRID:enc(q)
        for target in TARGETS:
            for key in ('base_psnr','af_psnr'):
                ok=[q for q,t in cache.items() if t[key]>=target]
                if not ok:enc(1);ok=[q for q,t in cache.items() if t[key]>=target]
                if not ok:continue
                lo=max(ok);hi=min([q for q,t in cache.items() if q>lo and t[key]<target] or [min(255,lo*2)])
                if lo==max(cache):enc(hi)
                while hi-lo>1:
                    q=(lo+hi)//2
                    if enc(q)[key]>=target:lo=q
                    else:hi=q
        # Recode the best three eligible base quantizers (per target, per
        # reconstruction). Fixed and embedded share the same overhead per q.
        todo=set()
        for target in TARGETS:
            for key in ('base_psnr','af_psnr'):
                ok=sorted([t for t in cache.values() if t[key]>=target],key=lambda t:t['old_bytes'])[:3]
                todo.update(t['q'] for t in ok)
        allrows.extend(cache.values())
        for q in sorted(todo):
            t=cache[q];b=streams[q];z=amc12.recode(b,mosaic=False);y=amc12.decode(z)
            assert np.array_equal(y,amc5.decode(b)) and len(z)<=len(b)
            f=mod.wrap(z,w,t['strength']);e=mod.wrap(z,w,t['strength'],embedded=True)
            yf=mod.decode(f,w);ye=mod.decode(e)
            assert np.array_equal(yf,ye) and abs(psnr(x,yf)-t['af_psnr'])<1e-10
            rb=measure(x,y,z,mode=mode,q=q,kind='base');rf=measure(x,yf,f,mode=mode,q=q,kind='fixed',strength=t['strength'])
            re=dict(rf,kind='embedded',bytes=len(e),sha256=hashlib.sha256(e).hexdigest())
            for k,r,blob in [('base',rb,z),('fixed',rf,f),('embedded',re,e)]:
                file=out/f'{mode}_{q}_{k}.amc';file.write_bytes(blob)
                candidates[k].append(r)
            pairs.append(dict(base=rb,fixed=rf,embedded=re))
    if reuse is not None:
        source=reuse/name/'results.json'
        previous=json.loads(source.read_text())
        if previous['manifest']['rgb_sha256']!=manifest['rgb_sha256']:raise ValueError('AVIF reuse source mismatch')
        avrows=previous['avif_grid']
        # Verify every selected full AVIF file and copy the bytes for this run.
        for fn in (reuse/name).glob('*.avif'):
            blob=fn.read_bytes();r=[r for r in avrows if r['sha256']==hashlib.sha256(blob).hexdigest()]
            if not r:raise ValueError('AVIF reuse digest mismatch')
            y=np.asarray(Image.open(io.BytesIO(blob)).convert('RGB'))
            if quality(x,y)!={k:r[0][k] for k in ('psnr_db','ssim')}:raise ValueError('AVIF reuse quality mismatch')
            (out/fn.name).write_bytes(blob)
    else:
        for sub in ('444','420'):
            cache={};streams={}
            def trial(q):
                if q not in cache:
                    b,y=avif(x,q,sub,speed);cache[q]=measure(x,y,b,subsampling=sub,q=q);streams[q]=b
                return cache[q]
            for q in AVGRID:trial(q)
            for target in TARGETS:
                ok=[q for q,t in cache.items() if t['psnr_db']>=target]
                if not ok:continue
                hi=min(ok);lo=max([q for q,t in cache.items() if q<hi and t['psnr_db']<target] or [0])
                while hi-lo>1:
                    q=(lo+hi)//2
                    if trial(q)['psnr_db']>=target:hi=q
                    else:lo=q
                cand=[t for t in cache.values() if t['psnr_db']>=target]
                if cand:
                    r=min(cand,key=lambda t:t['bytes']);blob=streams[r['q']]
                    (out/f'{sub}_{target:g}.avif').write_bytes(blob)
                    assert quality(x,np.asarray(Image.open(io.BytesIO(blob)).convert('RGB')))=={k:r[k] for k in ('psnr_db','ssim')}
            avrows.extend(cache.values())
    for target in TARGETS:
        def best(rr):
            rr=[r for r in rr if r['psnr_db']>=target]
            return min(rr,key=lambda r:r['bytes']) if rr else None
        b=best(candidates['base']);f=best(candidates['fixed']);e=best(candidates['embedded']);a=best(avrows)
        def choose(z):return min([r for r in (b,z) if r],key=lambda t:t['bytes']) if b or z else None
        selected.append(dict(target=target,base=b,fixed=f,embedded=e,family_fixed=choose(f),family_embedded=choose(e),avif=a))
    result=dict(image=name,group=group,manifest=manifest,family=family,grid=allrows,pairs=pairs,avif_grid=avrows,selected=selected)
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(name,'40dB', {k:v['bytes'] if v else None for k,v in selected[1].items() if k!='target'},'pair count',len(pairs),flush=True)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--model',required=True,type=Path);p.add_argument('--workers',type=int,default=6);p.add_argument('--speed',type=int,default=0);p.add_argument('--no-external',action='store_true');p.add_argument('--family',choices=('af','ad'),default='af');p.add_argument('--reuse-avif',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    w=amc13.load_model(a.model) if a.family=='af' else amc13_latent.load(a.model);items=[]
    for n,sha in DATA['test'].items():
        x,m=load(a.data,n,sha);items.append((Path(n).stem,x,w,'source-disjoint',m,a.out,a.speed,a.family,a.reuse_avif))
    if not a.no_external:
        for n,x in load_samples('external'):
            m=dict(name=n,shape=list(x.shape),rgb_sha256=hashlib.sha256(x.tobytes()).hexdigest())
            items.append((n,x,w,'reused-v12',m,a.out,a.speed,a.family,a.reuse_avif))
    if a.reuse_avif is not None:
        missing=[n for n,*_ in items if not (a.reuse_avif/n/'results.json').is_file()]
        if missing:raise ValueError('AVIF source run must finish first: '+', '.join(missing))
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        results=list(pool.map(run_one,items))
    (a.out/'summary.json').write_text(json.dumps(dict(targets=TARGETS,modes=MODES,grid=GRID,avif_grid=AVGRID,speed=a.speed,family=a.family,model_sha256=(amc13.model_hash(w) if a.family=='af' else amc13_latent.digest(w)).hex(),images=results),indent=2)+'\n')
if __name__=='__main__':main()
