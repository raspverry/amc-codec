"""Publish reproducible AMC12 public-reference measurements, no input images."""
import argparse,collections,json,math
from pathlib import Path

def read(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,separators=(',',':'))+'\n')
def compare(a,b):
    assert len(a)==len(b) and a and min(a)>0 and min(b)>0
    return dict(n=len(a),wins=sum(x<y for x,y in zip(a,b)),wins30=sum(x<=.7*y for x,y in zip(a,b)),
                geomean_ratio=math.exp(sum(math.log(x/y) for x,y in zip(a,b))/len(a)),total_ratio=sum(a)/sum(b),bytes=sum(a),reference_bytes=sum(b))
def columns(rows):
    names=list(dict.fromkeys(k for r in rows for k in r))
    return dict(columns=names,rows=[[r.get(k) for k in names] for r in rows])

def prior(ref,kind):
    out={}
    def add(r,key='bytes'):
        if r.get('psnr_db',0)>=40 and key in r:
            n=r['image'];out[n]=min(out.get(n,10**18),r[key])
    if kind=='public':
        for r in read(ref/'experiment8_synthetic_2026-12-15.json')['amc']:add(r)
        for im in read(ref/'synthetic_quick_2026-12-15.json')['samples']:
            for k,r in im['best'].items():
                if k!='AVIF' and r:add(r)
    d=read(ref/f'experiment9_{kind}_2026-12-15.json')
    for k in ('initial_selected','rate_selected'):
        for r in d[k]:add(r)
    d=read(ref/f'experiment10_{kind}_2026-12-15.json')
    for k in ('initial_selected','refinement_selected'):
        for r in d[k]:add(r)
    for r in d['recode']:add(r,'new_bytes')
    d=read(ref/f'experiment11_{kind}_2026-12-15.json')
    for r in d['selected']:add(dict(zip(d['selected_columns'],r)))
    return out

def agg(rows):
    def val(k):return [r[k] for r in rows]
    return dict(old_vs_avif=compare(val('baseline_bytes'),val('avif_bytes')),
                context_vs_old=compare(val('context_bytes'),val('baseline_bytes')),
                mosaic_vs_context=compare(val('mosaic_bytes'),val('context_bytes')),
                ar12_parent_vs_ar12=compare(val('parent_bytes'),val('ar12_bytes')),
                new_vs_old=compare(val('new_bytes'),val('baseline_bytes')),
                new_vs_avif=compare(val('new_bytes'),val('avif_bytes')))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('out/experiment12'));p.add_argument('--output',type=Path,default=Path('benchmarks/public_reference'));p.add_argument('--date',default='2026-12-15');a=p.parse_args()
    totals=collections.Counter();modes=collections.Counter();allrows=[];oldfam=[];newfam=[];famav=[];summary={}
    for ds in ('fresh','public','external'):
        d=read(a.root/ds/'summary.json');mosaic=read(a.root/(ds+'_mosaic')/'summary.json');ar12=read(a.root/(ds+'_rd')/'summary.json');parent=read(a.root/(ds+'_parent')/'summary.json')
        old={} if ds=='fresh' else prior(a.output,'public' if ds=='public' else 'independent')
        if ds=='external':
            manifests=read(a.output/'experiment10_independent_2026-12-15.json')['manifest']['samples'];hashes={Path(v['sample']).stem:v['rgb_sha256'] for v in manifests}
        elif ds=='public':
            hashes={r['image']:r['rgb_sha256'] for r in read(a.output/'synthetic_quick_2026-12-15.json')['manifest']}
        records=[];baselines=[];avs=[];recs=[];base_selected=[];new_selected=[];av_selected=[]
        for im in d['images']:
            n=im['image']
            if ds!='fresh' and n in hashes:assert hashes[n]==im['rgb_sha256']
            baseline=min(im['baseline_best'],key=lambda v:v['bytes']);rec=min(im['recoded_best'],key=lambda v:v['bytes']);mos=min((v for v in mosaic if v['image']==n),key=lambda v:v['bytes'])
            rd=next(v for v in ar12 if v['image']==n);pr=next(v for v in parent if v['image']==n);av=min(im['selected_avif'],key=lambda v:v['bytes'])
            assert im['rgb_sha256']==rd['rgb_sha256'] and pr['psnr_db']==rd['psnr_db'] and pr['old_bytes']==rd['bytes']
            assert all(v['psnr_db']>=40 for v in (baseline,rec,mos,rd,pr,av))
            options=[('context',rec),('mosaic',mos),('AR12-parent',pr)];chosen,f=min(options,key=lambda t:t[1]['bytes'])
            r=dict(image=n,width=im['width'],height=im['height'],rgb_sha256=im['rgb_sha256'],baseline_bytes=baseline['bytes'],context_bytes=rec['bytes'],mosaic_bytes=mos['bytes'],
                   ar12_bytes=rd['bytes'],parent_bytes=pr['bytes'],new_bytes=f['bytes'],new_mode=chosen+':'+f.get('mode','AR12'),new_psnr_db=f['psnr_db'],new_ssim=f['ssim'],
                   avif_bytes=av['bytes'],avif_mode=av['mode'],avif_q=av['q'],avif_psnr_db=av['psnr_db'],avif_ssim=av['ssim'])
            if n in old:
                r['previous_public_reference_minimum']=old[n];r['retained_reference_minimum']=min(old[n],f['bytes'])
                oldfam.append(old[n]);newfam.append(r['retained_reference_minimum']);famav.append(av['bytes'])
            records.append(r);baselines.extend(im['points']);avs.extend(im['avif']);recs.extend(im['recode'])
            base_selected.extend(im['baseline_best']);new_selected.extend(im['recoded_best']);av_selected.extend(im['selected_avif'])
        ac=dict(baseline_settings=len(baselines),avif_settings=len(avs),context_recode_pairs=len(recs),context_wins=sum(v['bytes']<v['old_bytes'] for v in recs),
                mosaic_pairs=len(mosaic),mosaic_wins=sum(v['bytes']<v['first_bytes'] for v in mosaic),ar12_files=len(ar12),parent_pairs=len(parent),parent_wins=sum(v['bytes']<v['old_bytes'] for v in parent))
        totals.update(ac);md=sum((collections.Counter(v.get('modes',{})) for v in recs),collections.Counter());modes.update(md)
        same=compare([r['bytes'] for r in recs],[r['old_bytes'] for r in recs])
        result=dict(dataset=ds,avif_speed=d['speed'],target_psnr_db=40,counts=ac,aggregate=agg(records),same_reconstruction_context=same,first_pass_replacement_mode_counts=md,
                    records=records,baseline_selected=columns(base_selected),context_selected=columns(new_selected),avif_selected=columns(av_selected),
                    context_recodes=columns(recs),mosaic=columns(mosaic),ar12=columns(ar12),parent=columns(parent))
        summary[ds]=dict(counts=ac,aggregate=result['aggregate'],same_reconstruction_context=same,records=records)
        write(a.output/f'experiment12_{ds}_{a.date}.json',result)
        write(a.output/f'experiment12_{ds}_baseline_grid_{a.date}.json',columns(baselines))
        write(a.output/f'experiment12_{ds}_avif_grid_{a.date}.json',columns(avs))
        allrows.extend(records)
    overall=dict(target_psnr_db=40,counts=totals,aggregate=agg(allrows),previous_public_reference_comparison=compare(newfam,oldfam),retained_reference_family_vs_avif=compare(newfam,famav),first_pass_replacement_mode_counts=modes,datasets=summary)
    write(a.output/f'experiment12_summary_{a.date}.json',overall)
    print(json.dumps({k:v for k,v in overall.items() if k!='datasets'},indent=2))
if __name__=='__main__':main()
