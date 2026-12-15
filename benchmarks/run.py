"""Reproducible, real-file benchmark; no source image is uploaded. Synthetic inputs are not photo benchmarks."""
import argparse,io,json,math,sys,time,hashlib
from pathlib import Path
from PIL import Image,ImageDraw
import numpy as np
from scipy.ndimage import gaussian_filter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc5,amc6

def synthetic():
    rng=np.random.default_rng(20261215);h,w=192,256;y,x=np.mgrid[:h,:w];a=np.clip(np.stack([28+.6*x,42+.75*y,70+.31*x+.25*y],-1),0,255).astype(np.uint8)
    yield 'smooth',a
    im=Image.new('RGB',(w,h),'#f3f4f5');d=ImageDraw.Draw(im);d.rounded_rectangle((14,17,242,175),radius=16,fill='#234263');d.rectangle((35,39,130,47),fill='#f8f8f8');d.rounded_rectangle((40,65,217,96),radius=8,fill='#aae8cf');d.rectangle((45,122,135,128),fill='#f5e3bc');d.rectangle((45,140,170,146),fill='#f5e3bc');yield 'graphic',np.asarray(im)
    n=gaussian_filter(rng.normal(size=(h,w)),2);n=n/(n.std()+1e-9);z=45*np.sin(x*.18+y*.06)+28*np.cos(y*.15)+10*n+8*rng.normal(size=(h,w));b=np.clip(np.stack([130+z,118+.8*z,142+.6*z],-1),0,255).astype(np.uint8);yield 'texture',b

def quality(x,y):
    x=x.astype(np.float64);y=y.astype(np.float64);mse=float(np.mean((x-y)**2));mx=gaussian_filter(x,(1.5,1.5,0));my=gaussian_filter(y,(1.5,1.5,0));vx=gaussian_filter(x*x,(1.5,1.5,0))-mx*mx;vy=gaussian_filter(y*y,(1.5,1.5,0))-my*my;cv=gaussian_filter(x*y,(1.5,1.5,0))-mx*my
    s=((2*mx*my+6.5025)*(2*cv+58.5225))/((mx*mx+my*my+6.5025)*(vx+vy+58.5225));s=s[5:-5,5:-5] if min(x.shape[:2])>10 else s
    return {'psnr_db':min(100.,10*math.log10(65025/mse)) if mse else 100.,'ssim':float(np.mean(s))}

def avif(x,q,sub,speed):
    f=io.BytesIO();Image.fromarray(x).save(f,format='AVIF',quality=q,subsampling={"444":"4:4:4","420":"4:2:0"}[sub],codec='aom',speed=speed,max_threads=1,range='full');z=f.getvalue();y=np.asarray(Image.open(io.BytesIO(z)).convert('RGB'));return z,y

def evaluate(name,x,a):
    points=[]
    def add(codec,mode,q,fn):
        t=time.perf_counter();z,y=fn();points.append({'image':name,'codec':codec,'mode':mode,'q':q,'bytes':len(z),'bpp':len(z)*8/x.shape[0]/x.shape[1],'seconds':time.perf_counter()-t,'stream_sha256':hashlib.sha256(z).hexdigest(),**quality(x,y)})
    for mode in ['444','420']:
        for q in ([60,75,85,92,96,100] if not a.quick else [65,82,93,100]):add('AVIF',mode,q,lambda q=q,mode=mode:avif(x,q,mode,a.speed))
    for c,mod,modes in [('AMC5',amc5,['wave_mix','wave_mix_420','bandklt_rd','poly_palette_cat','palette_cat']),('AMC6',amc6,['tree32','tree32_420','sepklt8','pyramid32'])]:
        for mode in modes:
            for q in ([4,8,12,18,28,44,72,120,220] if not a.quick else [5,10,20,40,80]):
                def f(mod=mod,mode=mode,q=q):
                    z=mod.encode(x,q,mode);return z,mod.decode(z)
                add(c,mode,q,f)
    return points

def main():
    p=argparse.ArgumentParser();p.add_argument('--input-dir',type=Path);p.add_argument('--out',type=Path,default=Path('out/benchmark'));p.add_argument('--speed',type=int,default=4,choices=range(11));p.add_argument('--psnr',type=float,default=40);p.add_argument('--quick',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    ims=synthetic() if a.input_dir is None else ((str(f.relative_to(a.input_dir)),np.asarray(Image.open(f).convert('RGB'))) for f in sorted(a.input_dir.rglob('*')) if f.suffix.lower() in ['.jpg','.jpeg','.png','.webp','.tif','.tiff'])
    rows=[];summ=[];manifest=[]
    for n,x in ims:
        manifest.append({'image':n,'width':x.shape[1],'height':x.shape[0],'rgb_sha256':hashlib.sha256(x.tobytes()).hexdigest()});r=evaluate(n,x,a);rows.extend(r);best={}
        for c in ['AVIF','AMC5','AMC6']:
            cand=[v for v in r if v['codec']==c and v['psnr_db']>=a.psnr];best[c]=min(cand,key=lambda v:v['bytes']) if cand else None
        # No replacement with a lower-quality file when a target is missed.
        summ.append({'image':n,'best':best});print(n,{k:v['bytes'] if v else None for k,v in best.items()},flush=True)
        (a.out/'points.json').write_text(json.dumps(rows,indent=2));(a.out/'summary.json').write_text(json.dumps({'psnr_floor_db':a.psnr,'avif_speed':a.speed,'dataset':'synthetic' if a.input_dir is None else 'local','manifest':manifest,'samples':summ},indent=2))
    if not rows:raise SystemExit('No images found.')
if __name__=='__main__':main()
