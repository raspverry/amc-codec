"""Publish AF13/AD13 benchmark summaries and source-level measurements."""
import argparse,json,math
from pathlib import Path
import numpy as np
from PIL import features

def ratio(pairs):
    p=[(int(a),int(b)) for a,b in pairs]
    if not p:return dict(n=0)
    a,b=map(np.array,zip(*p))
    return dict(n=len(p),wins=int(np.sum(a<b)),wins30=int(np.sum(a<=.7*b)),bytes=int(a.sum()),reference_bytes=int(b.sum()),total_ratio=float(a.sum()/b.sum()),geomean_ratio=float(np.exp(np.mean(np.log(a/b)))))

def select(*v):return min([x for x in v if x],key=lambda x:x['bytes'],default=None)
def save(p,d,compact=False):p.write_text((json.dumps(d,separators=(',',':')) if compact else json.dumps(d,indent=2))+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--af',required=True,type=Path);p.add_argument('--ad',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--controls',type=Path);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    af=json.loads((a.af/'summary.json').read_text());ad=json.loads((a.ad/'summary.json').read_text())
    assert af['speed']==ad['speed']==0 and af['targets']==ad['targets']
    ai={v['image']:v for v in af['images']};di={v['image']:v for v in ad['images']};assert set(ai)==set(di)
    previous=json.loads((Path(__file__).parent/'public_reference/experiment12_summary_2026-12-15.json').read_text())
    prior={r['image']:r for r in previous['datasets']['external']['records']}
    rec=[];pair_report={};points={}
    for label,d in [('af',ai),('ad',di)]:
        pp=[p for r in d.values() for p in r['pairs']]
        delta=np.array([p['fixed']['psnr_db']-p['base']['psnr_db'] for p in pp])
        pair_report[label]=dict(n=len(pp),psnr_positive=int(np.sum(delta>0)),psnr_negative=int(np.sum(delta<0)),psnr_equal=int(np.sum(delta==0)),mean_psnr_gain_db=float(delta.mean()),median_psnr_gain_db=float(np.median(delta)),max_psnr_gain_db=float(delta.max()),min_psnr_gain_db=float(delta.min()))
        points[label]=dict(recorded_settings=sum(len(x['grid']) for x in d.values()),recovered_images=sum(bool(x.get('recovered')) for x in d.values()))
        for name,r in d.items():
            # Individual per-image files under connector size limits.
            save(a.out/f'amc13_{label}_{name}_2026-12-15.json',r,compact=True)
    for n in sorted(ai):
        x,y=ai[n],di[n];assert x['manifest']['rgb_sha256']==y['manifest']['rgb_sha256']
        for f,g in zip(x['selected'],y['selected']):
            assert f['target']==g['target']
            if not y.get('recovered'):assert f['avif']==g['avif']
            # The canonical AF run records the full AVIF grid; recovered AD
            # records may hold a partial view of the same AVIF files.
            base=select(f['base'],g['base']);f1=select(base,f['fixed'],g['fixed']);e1=select(base,f['embedded'],g['embedded'])
            r=dict(image=n,group=x['group'],rgb_sha256=x['manifest']['rgb_sha256'],target=f['target'],base=base,af_fixed=f['fixed'],af_embedded=f['embedded'],ad_fixed=g['fixed'],ad_embedded=g['embedded'],family_fixed=f1,family_embedded=e1,avif=f['avif'])
            if n in prior and f['target']==40:
                old=prior[n];assert old['rgb_sha256']==r['rgb_sha256']
                r['previous_v12_bytes']=old['new_bytes']
                r['retained_fixed_bytes']=min(f1['bytes'],old['new_bytes'])
                r['retained_embedded_bytes']=min(e1['bytes'],old['new_bytes'])
            rec.append(r)
    aggregates={}
    for group in ('all','source-disjoint','reused-v12'):
        aggregates[group]={}
        for target in af['targets']:
            rr=[x for x in rec if x['target']==target and (group=='all' or group==x['group'])]
            def comp(k,j):
                return ratio((r[k]['bytes'],r[j]['bytes']) for r in rr if r[k] is not None and r[j] is not None)
            aggregates[group][str(target)]={k:comp(i,j) for k,i,j in [('fixed_vs_base','family_fixed','base'),('embedded_vs_base','family_embedded','base'),('fixed_vs_avif','family_fixed','avif'),('embedded_vs_avif','family_embedded','avif'),('base_vs_avif','base','avif')]}
            if target==40 and group=='reused-v12':
                for k in ('fixed','embedded'):
                    aggregates[group][str(target)][f'retained_{k}_vs_v12']=ratio((r[f'retained_{k}_bytes'],r['previous_v12_bytes']) for r in rr)
                    aggregates[group][str(target)][f'retained_{k}_vs_avif']=ratio((r[f'retained_{k}_bytes'],r['avif']['bytes']) for r in rr)
    out=dict(af_model_sha256=af['model_sha256'],ad_model_sha256=ad['model_sha256'],targets=af['targets'],modes=af['modes'],avif_speed=af['speed'],avif_version=features.version('avif'),base_candidates=points,avif_settings=sum(len(r['avif_grid']) for r in ai.values()),selected_pair_quality=pair_report,aggregates=aggregates,records=rec)
    if a.controls is not None:
        controls=json.loads(a.controls.read_text());extra={r['image']:r for r in controls};extension=[]
        for r in rec:
            if r['target']!=40:continue
            n=r['image'];b=r['family_embedded']['bytes']
            if n in extra:
                z=extra[n];assert r['rgb_sha256']==z['manifest']['rgb_sha256'];other=z['selected']
                b=min(b,other['bytes']);r['extra_amc12_control']=other
            else:b=min(b,r['previous_v12_bytes'])
            r['retained_extended_family_bytes']=b
            extension.append(dict(image=n,group=r['group'],bytes=b,avif_bytes=r['avif']['bytes']))
        out['extended_40dB_family']=dict(records=extension,aggregates={g:ratio((r['bytes'],r['avif_bytes']) for r in extension if g=='all' or r['group']==g) for g in ('all','source-disjoint','reused-v12')})
    save(a.out/'experiment13_summary_2026-12-15.json',out);print(json.dumps(dict(aggregates=aggregates,pairs=pair_report,counts=points,avif_settings=out['avif_settings']),indent=2))
if __name__=='__main__':main()
