"""Ablation: hand-designed codewords, same scalar escape and trained prior.

Uses same training / validation sources, vector samples and common objective.
Only probabilities are trained; centroid coordinates are never updated.
"""
import argparse,concurrent.futures as cf,itertools,json
from pathlib import Path
import numpy as np
from train14 import sample_set,rates,objective,LAM,PSEUDO
from data14 import load
import amc14 as av,rans

def dictionary():
    v=[np.zeros(4,dtype=int)]
    for a in (1,2,3):
        for i in range(4):
            for s in (-1,1):
                x=np.zeros(4,dtype=int);x[i]=s*a;v.append(x)
    for i,j in itertools.combinations(range(4),2):
        for a,b in itertools.product((-1,1),repeat=2):
            x=np.zeros(4,dtype=int);x[i]=a;x[j]=b;v.append(x)
    for x in itertools.product((-1,1),repeat=4):
        if len(v)==av.K:break
        v.append(np.array(x,int))
    assert len(v)==av.K
    return np.array(v,dtype=np.int16)*av.Q

def worker(args):
    g,v,val=args;r=rates(v);c=dictionary();rows=[];can=[]
    for weight in LAM:
        p=np.full(av.K+1,1/(av.K+1))
        for j in range(14):
            a,loss,d,b=objective(v,c,p,r,weight)
            cnt=np.bincount(a,minlength=av.K+1);p=(cnt+PSEUDO)/(len(v)+PSEUDO*(av.K+1))
        a,loss,d,b=objective(v,c,p,r,weight);f=rans.normalize(np.bincount(a,minlength=av.K+1)+PSEUDO)
        ids,k,z=av.choose(val,c,f,r,.22);vd=float(np.mean(np.sum((val-z)**2,axis=1)))
        vr=float(np.mean(-np.log2(f[ids].astype(float)/4096)+np.where(ids==0,av.scalar_rate(k,r),0)))
        can.append((vd+.22*vr,f));rows.append(dict(lambda_train=weight,validation_mse=vd,validation_rate_proxy=vr,validation_score=vd+.22*vr))
    i=int(np.argmin([x[0] for x in can]));return c,can[i][1],r,dict(group=g,selected_lambda=LAM[i],candidates=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--workers',type=int,default=3);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    tr=sample_set(load(a.data,'train'),a.workers,65000);va=sample_set(load(a.data,'validation'),a.workers,16250)
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:res=list(pool.map(worker,[(g,tr[g],va[g]) for g in range(av.G)]))
    m=av.check(tuple(np.stack([z[i] for z in res]) for i in range(3)));d=dict(format='AV14-analytic-ECVQ-Q4-v1',codewords_q4=m[0].tolist(),freq_q12=m[1].tolist(),scalar_rate_q8=m[2].tolist(),sha256=av.model_hash(m).hex(),research_only=True)
    (a.out/'amc14_fixed_model.json').write_text(json.dumps(d,separators=(',',':'))+'\n');(a.out/'fixed_training.json').write_text(json.dumps(dict(sha256=d['sha256'],groups=[z[3] for z in res]),indent=2)+'\n')
    print('analytic dictionary, trained prior',d['sha256'],flush=True)
if __name__=='__main__':main()
