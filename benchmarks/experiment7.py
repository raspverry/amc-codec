"""AMC7 exploratory actual bitstream evaluation with installed AMC5 legacy metrics; local datasets stay local."""
import argparse,sys,json,time,hashlib,concurrent.futures as cf,math
from pathlib import Path
import numpy as np
from PIL import Image
from run import quality
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'codec'))
import amc5,amc7

def one(args):
 p,out,quick=args;x=np.asarray(Image.open(p).convert('RGB'));name=p.stem;rows=[];best=None;blob=None
 def test(m,q,pf):
  nonlocal best,blob
  t=time.perf_counter();b=amc7.encode(x,q,m,pf);y=amc7.decode(b);r={'image':name,'mode':m,'q':q,'profile':pf,'bytes':len(b),'seconds':time.perf_counter()-t,'sha256':hashlib.sha256(b).hexdigest(),**quality(x,y)};rows.append(r)
  if r['psnr_db']>=40 and (best is None or r['bytes']<best['bytes']):best=r;blob=b
  return r
 cfg=[(m,0) for m in amc7.MODES]+[(m,1) for m in amc7.MODES if 'adapt' in m]
 for m,pf in cfg:
  r=[test(m,q,pf) for q in ([5,9,15,25] if quick else [3,6,9,14,20,32,50,80])];ok=[a['q'] for a in r if a['psnr_db']>=40];bad=[a['q'] for a in r if a['psnr_db']<40]
  if ok:
   lo=max(ok);hi=min([q for q in bad if q>lo] or [min(255,lo*2)])
   for _ in range(2):
    if hi-lo<=1:break
    q=(lo+hi)//2;a=test(m,q,pf);lo,hi=(q,hi) if a['psnr_db']>=40 else (lo,q)
  else:test(m,1,pf)
  (out/f'{name}_points.json').write_text(json.dumps(rows,indent=2))
 if best:
  (out/f'{name}_best.amc').write_bytes(blob);assert hashlib.sha256(blob).hexdigest()==best['sha256'];(out/f'{name}_best.json').write_text(json.dumps(best,indent=2))
 # Exact same 444 transform and q ablation, lower rate wins but tags also count.
 abl=[]
 for q in [6,10,18]:
  a=amc5.encode(x,q,'wave_mix');b=amc7.encode(x,q,'wave_context');assert np.array_equal(amc5.decode(a),amc7.decode(b));abl.append({'image':name,'q':q,'old_bytes':len(a),'new_bytes':len(b)})
 (out/f'{name}_ablation.json').write_text(json.dumps(abl,indent=2));print(name,best['bytes'] if best else None,len(rows),flush=True);return rows,best,abl

def main():
 p=argparse.ArgumentParser();p.add_argument('input_dir',type=Path);p.add_argument('--out',type=Path,default=Path('out/experiment7'));p.add_argument('--quick',action='store_true');p.add_argument('--workers',type=int,default=4);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);ps=sorted(a.input_dir.glob('*.png'))
 if not ps:raise SystemExit('No PNG inputs')
 with cf.ProcessPoolExecutor(max_workers=a.workers) as pool:r=list(pool.map(one,[(v,a.out,a.quick) for v in ps]))
 rows=[x for v,_,_ in r for x in v];best=[x for _,x,_ in r if x is not None];abl=[x for _,_,v in r for x in v]
 (a.out/'points.json').write_text(json.dumps(rows,indent=2));(a.out/'best.json').write_text(json.dumps(best,indent=2));(a.out/'ablation.json').write_text(json.dumps(abl,indent=2));print('points',len(rows),'exact reconstruction ablation',len(abl),'wins',sum(x['new_bytes']<x['old_bytes'] for x in abl),'ratio',math.exp(sum(math.log(x['new_bytes']/x['old_bytes']) for x in abl)/len(abl)),flush=True)
if __name__=='__main__':main()
