"""Recover actual-file measurements from an interrupted experiment13 run.

No claim about unsaved trial settings; AVIF comparisons include only the
materialized AVIF files. Useful for timeout recovery, not the full grid log.
"""
import argparse,concurrent.futures as cf,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from run import quality
from train13 import DATA,load
from experiment12 import load_samples
from experiment13 import TARGETS,MODES,GRID,AVGRID
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc12,amc13,amc13_latent

def recover(arg):
    name,x,group,manifest,root,avroot,family=arg
    out=root/name; mod=amc13 if family=='af' else amc13_latent
    candidates={k:[] for k in ('base','fixed','embedded')};pairs=[];av=[]
    for b in sorted(out.glob('*_base.amc')):
        prefix=b.name[:-9];mode,q=prefix.rsplit('_',1);q=int(q)
        fs=out/f'{prefix}_fixed.amc';es=out/f'{prefix}_embedded.amc'
        if not fs.exists() or not es.exists():continue
        rows=[]
        for k,p in [('base',b),('fixed',fs),('embedded',es)]:
            z=p.read_bytes();y=amc12.decode(z) if k=='base' else mod.decode(z)
            r=dict(bytes=len(z),sha256=hashlib.sha256(z).hexdigest(),mode=mode,q=q,kind=k,**quality(x,y))
            if k!='base':r['strength']=mod.HEAD.unpack_from(z)[2]
            candidates[k].append(r);rows.append(r)
        assert rows[1]['psnr_db']==rows[2]['psnr_db'] and rows[1]['ssim']==rows[2]['ssim']
        pairs.append(dict(zip(('base','fixed','embedded'),rows)))
    complete=avroot/name/'results.json'
    if complete.exists():
        r=json.loads(complete.read_text());assert r['manifest']['rgb_sha256']==manifest['rgb_sha256'];av=r['avif_grid'];scope='complete-avif-grid'
    else:
        for p in sorted((avroot/name).glob('*.avif')):
            b=p.read_bytes();y=np.asarray(Image.open(p).convert('RGB'))
            av.append(dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),subsampling=p.stem.split('_')[0],q=None,**quality(x,y)))
        scope='materialized-avif-files-only'
    selected=[]
    for target in TARGETS:
        def best(rr):return min([r for r in rr if r['psnr_db']>=target],key=lambda r:r['bytes'],default=None)
        b,f,e,a=[best(r) for r in (*candidates.values(),av)]
        def choose(z):return min([r for r in (b,z) if r],key=lambda t:t['bytes'],default=None)
        selected.append(dict(target=target,base=b,fixed=f,embedded=e,family_fixed=choose(f),family_embedded=choose(e),avif=a))
    return dict(image=name,group=group,manifest=manifest,family=family,recovered=True,avif_scope=scope,grid=[],pairs=pairs,avif_grid=av,selected=selected)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path);p.add_argument('--root',required=True,type=Path);p.add_argument('--avif-root',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--family',choices=('af','ad'),required=True);p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    args=[]
    for n,sha in DATA['test'].items():
        x,m=load(a.data,n,sha);args.append((Path(n).stem,x,'source-disjoint',m,a.root,a.avif_root,a.family))
    for n,x in load_samples('external'):
        m=dict(name=n,shape=list(x.shape),rgb_sha256=hashlib.sha256(x.tobytes()).hexdigest());args.append((n,x,'reused-v12',m,a.root,a.avif_root,a.family))
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:res=list(pool.map(recover,args))
    digest=amc13.model_hash(amc13.load_model()).hex() if a.family=='af' else amc13_latent.digest(amc13_latent.load()).hex()
    (a.out/'summary.json').write_text(json.dumps(dict(targets=TARGETS,modes=MODES,grid=GRID,avif_grid=AVGRID,speed=0,family=a.family,model_sha256=digest,recovered=True,images=res),indent=2)+'\n')
    for r in res:
        print(r['image'],r['avif_scope'],len(r['pairs']),{k:v['bytes'] if v else None for k,v in r['selected'][1].items() if k!='target'},flush=True)
if __name__=='__main__':main()
