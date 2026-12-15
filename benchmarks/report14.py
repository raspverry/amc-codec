"""Aggregate measured AMC14 files, not estimated rate proxies."""
import argparse,json,math
from pathlib import Path
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--experiment',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    root=a.experiment;dest=a.out;dest.mkdir(parents=True,exist_ok=True)
    def read(p):return json.loads((root/(p+'.json')).read_text())
    def index(rows):return {r['image']:r for r in rows}
    def write(name,obj):
        (dest/(name+'_2026-12-15.json')).write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n')
    avif=index(read('baseline/avif_summary'));old=index(read('baseline/amc_summary'));allvq=index(read('eval/summary')+read('eval19/summary'));mixed=index(read('mixed/summary'));pattern=index(read('pattern/summary'));alloc=index(read('alloc/summary'))
    prior=index(json.loads((Path(__file__).parent/'public_reference/experiment12_external_2026-12-15.json').read_text())['records'])
    train=read('train/training');fixed=read('fixed/fixed_training')
    val=[]
    for g,f in zip(train['groups'],fixed['groups']):
        assert all(all(a['objective']+1e-6>=b['objective'] for a,b in zip(c['objectives'],c['objectives'][1:])) for c in g['candidates'])
        u=next(c['validation_score'] for c in g['candidates'] if c['lambda_train']==g['selected_lambda']);v=next(c['validation_score'] for c in f['candidates'] if c['lambda_train']==f['selected_lambda'])
        val.append(dict(group=g['group'],learned=u,analytic=v,improvement=1-u/v))
    records=[]
    for n,q in alloc.items():
        u=allvq[n];v=mixed[n];pa=pattern[n];fresh=n in avif
        if fresh:b=old[n]['selected'];c=avif[n]['selected']
        else:
            r=prior[n];assert q['manifest']['rgb_sha256']==r['rgb_sha256']
            b=dict(bytes=r['new_bytes'],mode=r['new_mode'],psnr_db=r['new_psnr_db'],ssim=r['new_ssim'])
            c=dict(bytes=r['avif_bytes'],subsampling=r['avif_mode'],q=r['avif_q'],psnr_db=r['avif_psnr_db'],ssim=r['avif_ssim'])
        ref=dict(bytes=u['ar12_parent']['bytes'],psnr_db=u['ar12_parent']['psnr_db'],ssim=u['ar12_parent']['ssim'],mode='AR12-parent')
        candidates={'AMC12 family':b,'AR12-parent':ref,'AP14':pa,'AQ14':q}
        selections={}
        for distribution in ('fixed','embedded'):
            options={**candidates,'AV14-all-vector':u['learned'][distribution],'AV14-mixed':v['learned'][distribution]}
            label,z=min(options.items(),key=lambda t:t[1]['bytes'])
            selections[distribution]=dict(algorithm=label,bytes=z['bytes'],psnr_db=z['psnr_db'],ssim=z['ssim'])
            assert selections[distribution]['psnr_db']>=40
        assert c['psnr_db']>=40 and b['psnr_db']>=40
        records.append(dict(image=n,group=q['group'],manifest=q['manifest'],avif=c,old_family=b,ar12_parent=ref,all_vector=u,mixed=v,pattern=pa,allocation=q,retained=selections))
    def metric(rows,fn,ref):
        a=[fn(r) for r in rows];b=[ref(r) for r in rows];rat=[x/y for x,y in zip(a,b)]
        return dict(n=len(rows),bytes=sum(a),reference_bytes=sum(b),total_ratio=sum(a)/sum(b),geomean_ratio=math.exp(sum(map(math.log,rat))/len(rat)),wins=sum(x<1 for x in rat),wins30=sum(x<=.7 for x in rat))
    aggregate={}
    for k,rr in [('fresh-kodak',[r for r in records if r['group']=='kodak-source-disjoint']),('reused-v12',[r for r in records if r['group']=='reused-v12']),('combined',records)]:
        aggregate[k]={'old_vs_avif':metric(rr,lambda r:r['old_family']['bytes'],lambda r:r['avif']['bytes']),
            'allocation_vs_parent':metric(rr,lambda r:r['allocation']['bytes'],lambda r:r['ar12_parent']['bytes'])}
        for d in ('fixed','embedded'):
            aggregate[k][d+'_vs_avif']=metric(rr,lambda r:r['retained'][d]['bytes'],lambda r:r['avif']['bytes'])
            aggregate[k][d+'_vs_old']=metric(rr,lambda r:r['retained'][d]['bytes'],lambda r:r['old_family']['bytes'])
    summary=dict(target_psnr_db=40,avif_speed=0,train_vectors=train['train_vectors_total'],validation_vectors=train['validation_vectors_total'],validation_groups=val,validation_weighted_improvement=1-sum(r['learned'] for r in val)/sum(r['analytic'] for r in val),model_raw_bytes=4248,model_embedded_bytes=2826,model_sha256=train['model_sha256'],pattern_trials=sum(r['trace']['trials'] for r in pattern.values()),pattern_wins=sum(r['trace']['wins'] for r in pattern.values()),all_vector_learned_selected_bands=sum(r['learned']['trace']['selected_vq_bands'] for r in allvq.values()),mixed_learned_selected_bands=sum(r['learned']['trace']['selected_vq_bands'] for r in mixed.values()),aggregate=aggregate,records=records)
    write('experiment14_summary',summary);write('experiment14_avif_grid',list(avif.values()));write('experiment14_amc_grid',list(old.values()));write('amc14_training',train);write('amc14_analytic_training',fixed)
    print(json.dumps({k:v for k,v in summary.items() if k!='records'},indent=2))
if __name__=='__main__':main()
