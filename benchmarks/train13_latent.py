"""Conditional-centroid training from quantized AMC detail symbols.

Estimate E[sign(K)*Z-|K| | context,K!=0], with shrinkage toward zero;
validation chooses prior pseudocount and correction strength.
"""
import argparse,concurrent.futures as cf,json,sys
from pathlib import Path
import numpy as np
from train13 import DATA,load,Q,MODES
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc as a1,amc3 as a3,amc4 as a4,amc5 as a5,amc13_latent as ad

PRIORS=(0,32,256,2048)
STRENGTHS=(2,3,4,5,6)
def sample(args):
    name,x,q,mode=args
    y=(x.astype(np.float64)-128)@a3.C.T;sub=mode.endswith('_420')
    sums=np.zeros(ad.SHAPE);counts=np.zeros(ad.SHAPE,np.int64);squares=np.zeros(ad.SHAPE)
    for c in range(3):
        v=a4.wave(a3.down420(y[...,c]) if c and sub else y[...,c]);parents={}
        for o,sy,sx,l in a1.bands(*v.shape,4):
            z=v[sy,sx];s=a4.wstep(q,c,o,l,sub,0);pm=a4.parent_map(parents.get(o),z.shape)
            k=(a5.laplace_quant(z,s,0) if mode.startswith('wave_adapt') else a4.wquant(z,s,pm,.17)) if o else np.rint(z/s).astype(np.int32)
            parents[o]=k
            if not o:continue
            i=ad.indices(c,o,l,k,pm,mode);mask=k!=0
            # Conditional signed displacement: normalized coefficient distance
            # from its transmitted integer. No signal is derived from test.
            d=np.sign(k[mask])*(z[mask]/s)-abs(k[mask]);ix=(*i[:4],i[4][mask],i[5][mask])
            np.add.at(sums,ix,d);np.add.at(counts,ix,1);np.add.at(squares,ix,d*d)
    return sums,counts,squares,dict(image=name,q=q,mode=mode,symbols=int(counts.sum()))

def val_one(args):
    name,x,q,mode,weights=args
    b=a5.encode(x,q,mode);y=a5.decode(b);old=float(np.mean((x.astype(float)-y)**2))
    vals=[]
    for p,w in zip(PRIORS,weights):
        for s in STRENGTHS:
            z=ad.synthesis(b,w,s);mse=float(np.mean((x.astype(float)-z)**2))
            vals.append(dict(prior=p,strength=s,mse=mse))
    return dict(image=name,q=q,mode=mode,base_mse=old,candidates=vals)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--workers',type=int,default=6);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    ims={};manifest={}
    for split in ('train','validation'):
        ims[split]=[];manifest[split]=[]
        for name,sha in DATA[split].items():
            x,m=load(a.data,name,sha);ims[split].append((name,x));manifest[split].append(m)
    manifest['test_source_git_blobs']=DATA['test']
    args=[(n,x,q,m) for n,x in ims['train'] for q in Q for m in MODES]
    S=np.zeros(ad.SHAPE);N=np.zeros(ad.SHAPE,np.int64);E=np.zeros(ad.SHAPE);tr=[]
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for s,n,e,t in pool.map(sample,args):S+=s;N+=n;E+=e;tr.append(t)
        weights=[np.clip(np.rint(ad.SCALE*S/np.maximum(N+p,1)),-3072,3072).astype(np.int16) for p in PRIORS]
        print('trained symbols',int(N.sum()),flush=True)
        vr=list(pool.map(val_one,[(n,x,q,m,weights) for n,x in ims['validation'] for q in Q for m in MODES]))
    scores=[float(np.mean([v['candidates'][i]['mse']/max(v['base_mse'],1e-9) for v in vr])) for i in range(len(PRIORS)*len(STRENGTHS))]
    best=int(np.argmin(scores));pi,si=divmod(best,len(STRENGTHS));w=weights[pi]
    # Verify conditional centroid minimizes coefficient-domain SSE before
    # pixel validation; the learned table is quantized and regularized.
    z=w.astype(float)/ad.SCALE;old=float(E.sum());new=float((E-2*z*S+z*z*N).sum())
    model=dict(format='AD13-Q12-v1',prior=PRIORS[pi],validation_strength=STRENGTHS[si],sha256=ad.digest(w).hex(),weights_q12=w.tolist())
    (a.out/'amc13_latent_model.json').write_text(json.dumps(model,separators=(',',':'))+'\n')
    (a.out/'training_latent.json').write_text(json.dumps(dict(manifest=manifest,q=Q,modes=MODES,train_trace=tr,train_symbols=int(N.sum()),counts=N.tolist(),validation=vr,validation_scores=[dict(prior=p,strength=s,ratio=r) for (p,s),r in zip([(p,s) for p in PRIORS for s in STRENGTHS],scores)],chosen_prior=PRIORS[pi],chosen_strength=STRENGTHS[si],training_nonzero_sse_before=old,training_nonzero_sse_after=new,sha256=model['sha256']),indent=2)+'\n')
    print('best validation',scores[best],'prior',PRIORS[pi],'strength',STRENGTHS[si],'training coefficient sse ratio',new/old,flush=True)
if __name__=='__main__':main()
