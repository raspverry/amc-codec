"""Train AMC11 neural lifting using NumPy CPU or Apple Silicon MLX.

Private dataset paths stay local. Explicit split and file-content hash overlap
checks; exact file copies are rejected, but near-duplicates are not detected.
Checkpoints store weights only (optimizer state is not resumed).
"""
import argparse,hashlib,json,time,platform
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from PIL import Image,ImageOps
from train9 import generated
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc11,amc11_core as core
from autodiff11 import T,ADOps

QGRID=(3,5,8,12,18)


class Sources:
    def __init__(self,root,seed,count):
        self.paths=None;self.hashes=[]
        if root is None:self.images=[x for _,x in generated(seed,count,128,160)]
        else:
            self.paths=sorted(p for p in Path(root).rglob('*') if p.is_file() and p.suffix.lower() in ('.png','.jpg','.jpeg','.webp','.tiff','.tif','.bmp'))
            if not self.paths:raise ValueError('no source images')
            self.hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in self.paths]
            if len(set(self.hashes))!=len(self.hashes):raise ValueError('duplicate exact source files inside split')
    def __len__(self):return len(self.images) if self.paths is None else len(self.paths)
    @lru_cache(maxsize=48)
    def get(self,i):
        if self.paths is None:return self.images[i]
        with Image.open(self.paths[i]) as im:
            im=ImageOps.exif_transpose(im).convert('RGB')
            im.thumbnail((2048,2048),Image.Resampling.LANCZOS)
            return np.asarray(im)
    def batch(self,rng,batch,patch):
        arr=[]
        for i in rng.integers(0,len(self),batch):
            x=self.get(int(i));h,w=x.shape[:2]
            if min(h,w)<patch:x=np.pad(x,((0,max(0,patch-h)),(0,max(0,patch-w)),(0,0)),mode='edge');h,w=x.shape[:2]
            a=int(rng.integers(0,h-patch+1));b=int(rng.integers(0,w-patch+1));v=x[a:a+patch,b:b+patch]
            if rng.integers(0,2):v=v[:,::-1]
            if rng.integers(0,2):v=v[::-1]
            if rng.integers(0,2):v=v.transpose(1,0,2)
            arr.append(v)
        return (np.stack(arr).astype(np.float32)-128)/128


def bounded_np(p):
    for k,a in p.items():
        if k.endswith('.step'):p[k]=np.clip(a,-2.,2.)
        elif k.endswith('.prior'):p[k]=np.clip(a,-6.,2.)
        elif k.endswith('.gain'):p[k]=np.clip(a,-.5,2.)
        else:p[k]=np.clip(a,-3.,3.)
    return p


def save_atomic(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_bytes(data);tmp.replace(path)


def validation(params,levels,width,data,patch,batch,lambda_scale):
    # Quantize fixed model first, then evaluate actual reference data.
    packet=amc11.model_packet(params,levels,width);p,_,_=amc11.read_model(packet);rng=np.random.default_rng(1151)
    vv=[]
    for q in QGRID:
        for _ in range(2):
            x=data.batch(rng,batch,patch);l,m,r=core.objective(x,p,levels,q,core.NumpyOps,lambda_scale=lambda_scale)
            vv.append(dict(q=q,loss=float(l),pixel_mse=float(m)*128**2,proxy_bpp=float(r)))
    return dict(model_bytes=len(packet),model_sha256=hashlib.sha256(packet).hexdigest(),mean_loss=float(np.mean([v['loss'] for v in vv])),points=vv)


def train_cpu(p,levels,data,args):
    rng=np.random.default_rng(args.seed);m={k:np.zeros_like(v) for k,v in p.items()};v={k:np.zeros_like(a) for k,a in p.items()};trace=[]
    for i in range(1,args.steps+1):
        x=data.batch(rng,args.batch,args.patch);q=int(rng.choice(QGRID));pt={k:T(a) for k,a in p.items()}
        loss,mse,bpp=core.objective(T(x),pt,levels,q,ADOps,lambda_scale=args.lambda_scale);loss.backward()
        for k in p:
            if args.fixed and not (k.endswith('.step') or k.endswith('.prior') or k.endswith('.gain')):continue
            g=np.clip(pt[k].grad,-1.,1.);m[k]=.9*m[k]+.1*g;v[k]=.999*v[k]+.001*g*g
            p[k]=p[k]-np.float32(args.lr)*(m[k]/(1-.9**i))/(np.sqrt(v[k]/(1-.999**i))+1e-8)
        bounded_np(p)
        if i%args.log_every==0 or i==1 or i==args.steps:
            row=dict(step=i,q=q,loss=float(loss.x),pixel_mse=float(mse.x)*128**2,proxy_bpp=float(bpp.x));trace.append(row);print(json.dumps(row),flush=True)
        if i%args.checkpoint_every==0:save_atomic(args.out/'checkpoint.bin',amc11.model_packet(p,levels,args.width))
    return p,trace


def train_mlx(p,levels,data,args):
    import mlx.core as mx
    import mlx.optimizers as optim
    if args.mlx_device!='default':mx.set_default_device(mx.cpu if args.mlx_device=='cpu' else mx.gpu)
    # MLX optimizer and pure function value_and_grad, shared with CPU graph.
    ops=core.MLXOps(mx);rng=np.random.default_rng(args.seed)
    params={k:mx.array(v,dtype=mx.float32) for k,v in p.items()}
    opt=optim.Adam(learning_rate=args.lr,bias_correction=True)
    def loss_fn(params,x,q):
        return core.objective(x,params,levels,q,ops,lambda_scale=args.lambda_scale)
    grad_fn=mx.value_and_grad(loss_fn)
    trace=[]
    for i in range(1,args.steps+1):
        x=mx.array(data.batch(rng,args.batch,args.patch));q=int(rng.choice(QGRID))
        (loss,mse,bpp),grads=grad_fn(params,x,q)
        grads={k:mx.clip(v,-1.,1.) if not args.fixed or k.endswith('.step') or k.endswith('.prior') or k.endswith('.gain') else mx.zeros_like(v) for k,v in grads.items()}
        params=opt.apply_gradients(grads,params)
        params={k:mx.clip(v,-2.,2.) if k.endswith('.step') else mx.clip(v,-6.,2.) if k.endswith('.prior') else mx.clip(v,-.5,2.) if k.endswith('.gain') else mx.clip(v,-3.,3.) for k,v in params.items()}
        mx.eval(params,opt.state,loss,mse,bpp)
        if i%args.log_every==0 or i==1 or i==args.steps:
            row=dict(step=i,q=q,loss=float(loss.item()),pixel_mse=float(mse.item())*128**2,proxy_bpp=float(bpp.item()));trace.append(row);print(json.dumps(row),flush=True)
        if i%args.checkpoint_every==0:save_atomic(args.out/'checkpoint.bin',amc11.model_packet({k:np.array(v) for k,v in params.items()},levels,args.width))
    return {k:np.array(v) for k,v in params.items()},trace


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--backend',choices=('cpu','mlx'),default='cpu')
    p.add_argument('--mlx-device',choices=('default','cpu','gpu'),default='default')
    p.add_argument('--train-dir',type=Path);p.add_argument('--val-dir',type=Path);p.add_argument('--train-count',type=int,default=96);p.add_argument('--val-count',type=int,default=16);p.add_argument('--out',type=Path,default=Path('out/experiment11/learned'))
    p.add_argument('--levels',type=int,default=3);p.add_argument('--width',type=int,default=16);p.add_argument('--steps',type=int,default=500)
    p.add_argument('--patch',type=int,default=32);p.add_argument('--batch',type=int,default=6);p.add_argument('--lr',type=float,default=.002)
    p.add_argument('--lambda-scale',type=float,default=1.5);p.add_argument('--seed',type=int,default=1101)
    p.add_argument('--checkpoint-every',type=int,default=100);p.add_argument('--log-every',type=int,default=100)
    p.add_argument('--fixed',action='store_true',help='Freeze zero lifting networks; train quantizers and priors only')
    p.add_argument('--resume-model',type=Path,help='Weights only; starts a new optimizer and RNG sequence')
    a=p.parse_args()
    if (a.train_dir is None)!=(a.val_dir is None):p.error('supply both disjoint train and validation dirs')
    if a.patch%(1<<a.levels) or min(a.patch,a.batch,a.steps,a.checkpoint_every,a.log_every,a.train_count,a.val_count)<1:p.error('invalid training dimensions')
    if a.resume_model and a.fixed:p.error('fixed baseline does not accept a resume model')
    if a.backend=='mlx':
        try:import mlx.core as mx
        except ImportError:p.error('MLX is unavailable; install requirements-mlx.txt on an Apple Silicon Mac or use --backend cpu')
    train=Sources(a.train_dir,110061,a.train_count);val=Sources(a.val_dir,110077,a.val_count)
    if set(train.hashes)&set(val.hashes):p.error('train/validation exact-file overlap')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.resume_model:
        params,lev,w=amc11.read_model(amc11.load_model(a.resume_model))
        if (lev,w)!=(a.levels,a.width):p.error('resume architecture mismatch')
        params={k:v.astype(np.float32) for k,v in params.items()}
    else:params=core.init(a.levels,a.width,a.seed,a.fixed)
    manifest=dict(kind='generated only' if a.train_dir is None else 'local user data',train_count=len(train),val_count=len(val),train_seed=110061 if a.train_dir is None else None,val_seed=110077 if a.val_dir is None else None,train_hashes=train.hashes,val_hashes=val.hashes)
    (a.out/'split.json').write_text(json.dumps(manifest,indent=2)+'\n')
    start=time.perf_counter()
    before=validation(params,a.levels,a.width,val,a.patch,a.batch,a.lambda_scale)
    fn=train_cpu if a.backend=='cpu' else train_mlx
    params,trace=fn(params,a.levels,train,a)
    after=validation(params,a.levels,a.width,val,a.patch,a.batch,a.lambda_scale)
    packet=amc11.model_packet(params,a.levels,a.width);save_atomic(a.out/'model.bin',packet)
    result=dict(backend=a.backend,mlx_device=a.mlx_device if a.backend=='mlx' else None,platform=platform.platform(),levels=a.levels,width=a.width,steps=a.steps,batch=a.batch,patch=a.patch,seed=a.seed,lambda_scale=a.lambda_scale,learning_rate=a.lr,fixed=a.fixed,weights_only_resume=bool(a.resume_model),training_kind=manifest['kind'],train_count=len(train),val_count=len(val),validation_before=before,validation_after=after,trace=trace,model_bytes=len(packet),model_sha256=hashlib.sha256(packet).hexdigest(),seconds=time.perf_counter()-start)
    (a.out/'training.json').write_text(json.dumps(result,indent=2)+'\n');print('finished',json.dumps({k:result[k] for k in ('backend','fixed','model_bytes','model_sha256','seconds')}),flush=True)
if __name__=='__main__':main()
