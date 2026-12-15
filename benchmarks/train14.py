"""Train rate-constrained Q4 vector centroids and their discrete priors.

Noncommercial research model, BSDS500 train/validation only. Test source
pixels are not read. The escape path keeps the scalar quantization option.
"""
import argparse,concurrent.futures as cf,json,sys,time
from pathlib import Path
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from data14 import load
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc,amc10 as a10,amc14 as av,rans

STEPS=(3,6,10,17,28,48)
LAM=(.08,.22,.55)
PSEUDO=8.
CAP=65000

def gather(args):
    n,x,m=args;rng=np.random.default_rng(int(m['rgb_sha256'][:8],16));co=a10.transform(x);out=[[] for _ in range(av.G)]
    for o,sy,sx,l in amc.bands(*x.shape[:2],4):
        if o==0:continue
        v=co[sy,sx]
        if min(v.shape[:2])<2:continue
        for c in range(3):
            a=av.vectors(v[...,c]);ix=rng.choice(len(a),min(100,len(a)),replace=False)
            for s in STEPS:
                d=s*(1 if c==0 else 1.5)
                out[av.group(c,o)].append(a[ix]/d)
    return [np.concatenate(v).astype(np.float32) if v else np.empty((0,4),np.float32) for v in out]

def sample_set(images,workers,cap):
    with cf.ProcessPoolExecutor(max_workers=workers) as pool:data=list(pool.map(gather,images))
    rng=np.random.default_rng(140026);out=[]
    for g in range(av.G):
        v=np.concatenate([d[g] for d in data]);ix=rng.choice(len(v),min(cap,len(v)),replace=False);out.append(v[ix].astype(np.float32))
    return out

def rates(v):
    k=np.rint(v).astype(np.int32);cnt=np.bincount(np.minimum(abs(k),av.M).ravel(),minlength=av.M+1)+1
    return np.rint(256*-np.log2(cnt/cnt.sum())).astype(np.uint16)

def assignment(v,c,p,r,weight):
    k=np.rint(v).astype(np.int32);er=av.scalar_rate(k,r)-np.log2(p[0]);d0=np.sum((v-k)**2,axis=1)
    co=c.astype(np.float32)/av.Q;cost0=-np.log2(p[1:])
    ix=np.empty(len(v),np.int32);dist=np.empty(len(v),np.float64);rr=np.empty(len(v),np.float64)
    for start in range(0,len(v),8192):
        i=slice(start,min(start+8192,len(v)));a=v[i]
        d=np.maximum(np.sum(a*a,axis=1)[:,None]+np.sum(co*co,axis=1)[None]-2*a@co.T,0.)
        cc=d+weight*cost0;j=np.argmin(cc,axis=1);ys=cc[np.arange(len(a)),j]<d0[i]+weight*er[i]
        ix[i]=np.where(ys,j+1,0)
        # Direct residual computation for objective, not dot-product approximation.
        z=np.where(ys[:,None],co[j],k[i])
        dist[i]=np.sum((a-z)**2,axis=1);rr[i]=np.where(ys,cost0[j],er[i])
    return ix,dist,rr

def objective(v,c,p,r,w):
    i,d,b=assignment(v,c,p,r,w)
    risk=float(np.sum(d+w*b)-w*PSEUDO*np.log2(p).sum())
    return i,risk,float(d.mean()),float(b.mean())

def train_one(args):
    g,v,validation=args;r=rates(v);rng=np.random.default_rng(1000+g)
    # Only initialize compact codewords from vectors within the representable
    # range. The scalar escape covers the full integer range.
    good=v[(np.max(abs(v),axis=1)<32)&(np.max(abs(v),axis=1)>.2)]
    if len(good)<av.K:raise ValueError('insufficient training samples')
    km=MiniBatchKMeans(n_clusters=av.K-1,batch_size=2048,max_iter=30,n_init=1,random_state=1400+g)
    km.fit(good)
    initial=np.vstack((np.zeros((1,4)),km.cluster_centers_))
    initial=np.clip(np.rint(initial*av.Q),-512,512).astype(np.int16)
    # Free scalar baseline distribution, plus the K learned entries.
    candidates=[];traces=[]
    for weight in LAM:
        c=initial.copy();p=np.full(av.K+1,1/(av.K+1));last=float('inf');trace=[]
        for it in range(14):
            a,risk,d,b=objective(v,c,p,r,weight)
            if risk>last+1e-4:raise AssertionError('ECVQ objective increased')
            last=risk;cnt=np.bincount(a,minlength=av.K+1);trace.append(dict(iter=it,objective=risk,mse_vector=d,rate_proxy=b,escape=int(cnt[0]),active=int(np.sum(cnt[1:]>0))))
            p=(cnt+PSEUDO)/(len(v)+PSEUDO*(av.K+1))
            # Conditional means are exact optimal centroids under squared
            # error; nearest Q4 lattice point is optimal per coordinate.
            for i in range(2,av.K+1):
                z=v[a==i]
                if len(z):c[i-1]=np.clip(np.rint(np.mean(z,axis=0,dtype=np.float64)*av.Q),-512,512)
        a,loss,d,b=objective(v,c,p,r,weight);assert loss<=last+1e-4
        trace.append(dict(iter=14,objective=loss,mse_vector=d,rate_proxy=b,escape=int(np.sum(a==0)),active=int(len(np.unique(a[a!=0])))))
        f=rans.normalize(np.bincount(a,minlength=av.K+1)+PSEUDO)
        # Freeze Q12 prior, select model using validation rate-distortion
        # at a common tradeoff 0.22; not selected from any test pixels.
        ids,k,z=av.choose(validation,c,f,r,.22)
        vd=float(np.mean(np.sum((validation-z)**2,axis=1)))
        vr=float(np.mean(-np.log2(f[ids].astype(float)/4096)+np.where(ids==0,av.scalar_rate(k,r),0.)))
        score=vd+.22*vr
        traces.append(dict(lambda_train=weight,objectives=trace,validation_mse=vd,validation_rate_proxy=vr,validation_score=score))
        candidates.append((score,c,f))
    best=int(np.argmin([x[0] for x in candidates]));_,c,f=candidates[best]
    print('group',g,'train',len(v),'validation',len(validation),'lambda',LAM[best],'score',candidates[best][0],flush=True)
    return c,f,r,dict(group=g,train_vectors=len(v),validation_vectors=len(validation),selected_lambda=LAM[best],candidates=traces)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--workers',type=int,default=3);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    train=load(a.data,'train');validation=load(a.data,'validation')
    tr=sample_set(train,a.workers,CAP);va=sample_set(validation,a.workers,CAP//4)
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:res=list(pool.map(train_one,[(g,tr[g],va[g]) for g in range(av.G)]))
    m=av.check(tuple(np.stack([z[i] for z in res]) for i in range(3)))
    d=dict(format='AV14-ECVQ-Q4-v1',codewords_q4=m[0].tolist(),freq_q12=m[1].tolist(),scalar_rate_q8=m[2].tolist(),sha256=av.model_hash(m).hex(),research_only=True)
    (a.out/'amc14_model.json').write_text(json.dumps(d,separators=(',',':'))+'\n')
    trace=dict(model_sha256=d['sha256'],train=[m for _,x,m in train],validation=[m for _,x,m in validation],steps=STEPS,lambda_train=LAM,validation_lambda=.22,pseudocount=PSEUDO,groups=[z[3] for z in res],train_vectors_total=sum(len(v) for v in tr),validation_vectors_total=sum(len(v) for v in va))
    (a.out/'training.json').write_text(json.dumps(trace,indent=2)+'\n')
    print('model',d['sha256'],'training vectors',trace['train_vectors_total'],'validation vectors',trace['validation_vectors_total'],flush=True)
if __name__=='__main__':main()
