"""Train the AF13 quantization-conditioned reconstruction model, source split.

Images from scikit-image v0.25.2; input files are supplied locally, not copied
into the repository. Source hashes and split are pinned below.
"""
import argparse,concurrent.futures as cf,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc5,amc13

DATA={
 'train':{'coffee.png':'f8350bf7e6e22734667f8c86fd230a741370fbcb','chelsea.png':'fae212d2befa8926f05d7cf06c799f06b81545ab','brick.png':'79941ecd6605663c653e03c85b4ca7e59b3c4412','grass.png':'ad94f989fb34add3e83a98f2232971106a69afda','gravel.png':'bfc8579aea31cb7728fcd3fcfdfb6a9da9759bec','hubble_deep_field.jpg':'50c1b81aea1d565d78741387b5279bbed0ba4ce8'},
 'validation':{'rocket.jpg':'32bdd33960c60d012fc71b5fd80a7ccc24d3b906','moon.png':'6a6f077e78df2b0e759f14e68bae31c8ad62f06f'},
 'test':{'astronaut.png':'834cda0012478c5edc8d43bade96d315dedeaab4','camera.png':'cdb3405d0086639638a13a2c72bfb646060180e2','coins.png':'f0bebd64c6d8695b90b7a89b236f97947a009f29'}}
Q=(4,8,12,18,28,40)
MODES=('wave_mix','wave_adapt','wave_mix_420')
RIDGES=(.001,.01,.05,.2,1.)
F=amc13.FEATURES;G=amc13.GROUPS

def load(root,name,gitsha,limit=384):
    p=root/name;b=p.read_bytes()
    if hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()!=gitsha:raise ValueError('source mismatch: '+name)
    with Image.open(p) as im:
        im=im.convert('RGB');im.thumbnail((limit,limit),Image.Resampling.LANCZOS);x=np.array(im)
    return x,dict(name=name,git_blob_sha=gitsha,file_sha256=hashlib.sha256(b).hexdigest(),rgb_sha256=hashlib.sha256(x.tobytes()).hexdigest(),shape=list(x.shape))

def chunks(args):
    name,x,q,mode,seed=args
    b=amc5.encode(x,q,mode);y=amc5.decode(b);v=amc13.components(y)
    rng=np.random.default_rng(seed);per=25000
    # Sample pixels independently of target residual. Normalizing by q
    # balances quantizer scales and models a continuous normalized residual.
    ix=np.sort(rng.choice(x.shape[0]*x.shape[1],min(per,x.shape[0]*x.shape[1]),replace=False))
    f,g=amc13.features(v,q,0,len(y));f=f.reshape(-1,F)[ix].astype(np.float64)/q;g=g.ravel()[ix]
    d=(x.astype(np.float64)-y).reshape(-1,3)[ix]/q
    A=np.zeros((G,F,F));B=np.zeros((G,F,3));N=np.zeros(G,np.int64)
    for i in range(G):
        m=g==i;z=f[m];r=d[m];A[i]=z.T@z;B[i]=z.T@r;N[i]=len(z)
    return A,B,N,dict(image=name,q=q,mode=mode,pixels=len(ix),base_bytes=len(b))

def fit(A,B,N,ridge):
    # Normal equations of squared loss with ridge λ*N_g, including bias.
    w=np.stack([np.linalg.solve(A[i]+np.eye(F)*(max(N[i],1)*ridge),B[i]) for i in range(G)])
    return np.clip(np.rint(w*amc13.SCALE),-32768,32767).astype(np.int16)

def val_one(args):
    name,x,q,mode,weights=args
    b=amc5.encode(x,q,mode);y=amc5.decode(b)
    old=float(np.mean((x.astype(float)-y)**2));vals=[]
    for ridge,w in zip(RIDGES,weights):
        z=amc13.correction(y,q,w,4);mse=float(np.mean((x.astype(float)-z)**2))
        vals.append(dict(ridge=ridge,mse=mse))
    return dict(image=name,q=q,mode=mode,base_mse=old,candidates=vals)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--workers',type=int,default=6);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    ims={};manifest={}
    for split,ds in DATA.items():
        # Do not open test pixels during training.
        if split=='test':continue
        ims[split]=[];manifest[split]=[]
        for name,sha in ds.items():
            x,m=load(a.data,name,sha);ims[split].append((name,x));manifest[split].append(m)
    manifest['test_source_git_blobs']=DATA['test']
    args=[(name,x,q,mode,13000+i*1000+j*100+k) for i,(name,x) in enumerate(ims['train']) for j,q in enumerate(Q) for k,mode in enumerate(MODES)]
    traces=[];A=np.zeros((G,F,F));B=np.zeros((G,F,3));N=np.zeros(G,np.int64)
    with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:
        for i,(aa,bb,nn,t) in enumerate(pool.map(chunks,args)):
            A+=aa;B+=bb;N+=nn;traces.append(t)
            if (i+1)%18==0:print('train',i+1,'/',len(args),'pixels',int(N.sum()),flush=True)
        weights=[fit(A,B,N,r) for r in RIDGES]
        va=[(name,x,q,mode,weights) for name,x in ims['validation'] for q in Q for mode in MODES]
        vr=list(pool.map(val_one,va))
    # Select using validation only: equal weight per settings, relative MSE.
    scores={str(r):float(np.mean([v['candidates'][i]['mse']/max(v['base_mse'],1e-9) for v in vr])) for i,r in enumerate(RIDGES)}
    best=min(range(len(RIDGES)),key=lambda i:scores[str(RIDGES[i])]);w=weights[best]
    model=dict(format='AF13-Q12-v1',ridge=RIDGES[best],sha256=amc13.model_hash(w).hex(),weights_q12=w.tolist())
    (a.out/'amc13_model.json').write_text(json.dumps(model,separators=(',',':'))+'\n')
    (a.out/'training.json').write_text(json.dumps(dict(manifest=manifest,q=Q,modes=MODES,train_trace=traces,train_pixels=int(N.sum()),group_counts=N.tolist(),validation=vr,validation_scores=scores,chosen_ridge=RIDGES[best],model_sha256=model['sha256']),indent=2)+'\n')
    print('validation relative mse',scores,'selected',RIDGES[best], 'model',model['sha256'],flush=True)
if __name__=='__main__':main()
