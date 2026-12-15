"""Publish frozen generated weights and nonprivate experiment results.
Development sources and per-image results are intentionally not published.
"""
import argparse,base64,collections,csv,hashlib,json,math
from pathlib import Path

def read(p):return json.loads(p.read_text())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def compare(a,b):
    common=sorted(set(a)&set(b))
    if not common:return dict(n=0)
    x,y=[a[k] for k in common],[b[k] for k in common]
    return dict(n=len(common),wins=sum(u<v for u,v in zip(x,y)),wins_30pct=sum(u<=.7*v for u,v in zip(x,y)),
                geomean_ratio=math.exp(sum(math.log(u/v) for u,v in zip(x,y))/len(common)),
                total_ratio=sum(x)/sum(y),bytes=sum(x),reference_bytes=sum(y))

def selected(rows,quality=40.):
    a={}
    for r in rows:
        if r['psnr_db']>=quality:
            n=r['image']
            if n not in a or r['bytes']<a[n]['bytes']:a[n]=r
    return a

def summary(d,av,previous=None):
    o=dict(candidate_settings=len(d['points']),selected_pairs=len(d['best']),fresh_AVIF_settings=len(d['avif']),
           entropy_tag_counts=dict(collections.Counter(t for r in d['points'] for t in r['entropy_tags'])),models=d['models'],thresholds={})
    for t in d['targets']:
        a={k:v['bytes'] for k,v in selected(av,t).items()}
        rr={m:{v['image']:v for v in d['best'] if v['target']==t and v['mode']==m} for m in ('fixed','learned')}
        shared={m:{k:v['shared_bytes'] for k,v in r.items()} for m,r in rr.items()}
        standalone={m:{k:v['bytes'] for k,v in r.items()} for m,r in rr.items()}
        info=dict(learned_vs_fixed=compare(standalone['learned'],standalone['fixed']),shared_learned_vs_fixed=compare(shared['learned'],shared['fixed']))
        for m in rr:
            c=compare(standalone[m],a);s=compare(shared[m],a)
            info[m]=dict(candidates=len(rr[m]),standalone_vs_AVIF=c,shared_vs_AVIF=s,
                         amortized_total_ratio=(s['bytes']+d['models'][m]['bytes'])/s['reference_bytes'] if s['n'] else None)
        if previous is not None and t==40:
            family={n:min(previous[n],*(standalone[m].get(n,10**20) for m in rr)) for n in previous}
            info['retained_family']=compare(family,a)
            info['new_family_wins']=sum(family[n]<previous[n] for n in family)
        o['thresholds'][str(int(t))]=info
    return o

def pack_data(d,old_av):
    cols=list(d['points'][0]);bcols=list(d['best'][0]);avcols=list(old_av[0])
    return dict(columns=cols,selected_columns=bcols,avif_columns=avcols,
        points=[[r[k] for k in cols] for r in d['points']],selected=[[r[k] for k in bcols] for r in d['best']],
        avif=[[r.get(k) for k in avcols] for r in old_av])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('out/experiment11'))
    p.add_argument('--old',type=Path,default=Path('out/experiment9'));p.add_argument('--previous-family',type=Path,default=Path('../AMC_RnD_v0.5/results/selected_40db_v05.csv'))
    p.add_argument('--output',type=Path,default=Path('benchmarks/public_reference'));p.add_argument('--date',default='2026-12-15');a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    for m in ('fixed','learned'):
        folder=a.root/f'{m}_cond';b=(folder/'model.bin').read_bytes();d=read(folder/'training.json')
        assert d['training_kind']=='generated only' and d['model_sha256']==hashlib.sha256(b).hexdigest()
        d['model_base64']=base64.b64encode(b).decode()
        write(a.output/f'amc11_{m}_model_{a.date}.json',d)
    for tag in ('public','fresh','independent','dev'):
        d=read(a.root/tag/'summary.json');prev=None
        if tag=='dev':
            names={r['image'] for r in d['points']};old=[v for v in csv.DictReader(a.previous_family.open()) if v['image'] in names]
            av=[dict(image=v['image'],bytes=int(v['bytes']),psnr_db=float(v['psnr']),speed=int(v['avif_speed'])) for v in old if v['codec']=='AVIF']
            prev={n:min(int(v['bytes']) for v in old if v['image']==n and v['codec']!='AVIF') for n in names}
            for r in read(Path('out/experiment7/best.json'))+read(Path('out/experiment10/refine_dev/summary.json'))['best']:
                if r.get('target',40)==40 and r['psnr_db']>=40 and r['image'] in prev:prev[r['image']]=min(prev[r['image']],r['bytes'])
            # Earlier development references were selected at 40 dB only.
            d['targets']=[40.]
            out=dict(dataset='nine reused development images; private individual records withheld',AVIF_reference='reused mixed libaom speed 0/2',aggregate=summary(d,av,prev))
            out['previous_AVIF_speed_counts']=dict(collections.Counter(r['speed'] for r in selected(av).values()))
            write(a.output/f'experiment11_development_aggregate_{a.date}.json',out)
        else:
            av=d['avif'] if tag=='fresh' else read(a.old/tag/'summary.json')['avif']
            out=dict(dataset={'public':'six reused procedural images','fresh':'three fresh procedural images, seed 111099','independent':'two reused external reference images'}[tag],AVIF_reference='fresh libaom speed 0' if tag=='fresh' else 'reused AMC9 libaom speed 0',aggregate=summary(d,av))
            out.update(pack_data(d,av))
            # Compact rows prevent repeated field names dominating file size.
            for key in ('points','selected','avif'):
                out[key]=[list(row) for row in out[key]]
            (a.output/f'experiment11_{tag}_{a.date}.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
if __name__=='__main__':main()
