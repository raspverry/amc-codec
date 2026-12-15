"""Independent numerical checks of math used to motivate AMC13.

Gaussian models are theoretical diagnostics, not measured image codestreams.
"""
import argparse,json,math
from pathlib import Path
import numpy as np

def waterfill(v,d):
    if not 0<d<np.sum(v):raise ValueError('distortion')
    lo,hi=0.,float(max(v))
    for _ in range(80):
        m=(lo+hi)/2
        if np.minimum(v,m).sum()<d:lo=m
        else:hi=m
    theta=(lo+hi)/2;di=np.minimum(v,theta)
    return theta,di,.5*np.log2(v/di).sum()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rng=np.random.default_rng(130012);n=500000
    # Forward test channel: X~N(0,v), Y=eta X+N(0,d).
    # MI = .5 log2(1+eta² v/d); eta²=1-d/v.
    rows=[]
    for v,d in ((16.,1.),(9.,3.),(4.,3.5)):
        eta=math.sqrt(1-d/v);x=rng.normal(0,math.sqrt(v),n);y=eta*x+rng.normal(0,math.sqrt(d),n)
        rho=float(np.corrcoef(x,y)[0,1]);sample_mi=-.5*math.log2(1-rho*rho)
        exact=.5*math.log2(v/d);mmse=np.mean((x-eta*y)**2)
        assert abs(sample_mi-exact)<.012 and abs(mmse/d-1)<.012
        rows.append(dict(variance=v,distortion=d,eta=eta,analytic_mi_bits=exact,estimated_gaussian_mi_bits=sample_mi,linear_mmse=float(mmse)))
    v=np.array([.1,.5,1.,3.,8.,16.]);d=5.;theta,di,bits=waterfill(v,d)
    assert abs(di.sum()-d)<1e-10
    # Perturb distortion allocations with feasible, zero-sum movements.
    # KKT optimality implies none should reduce the Gaussian rate.
    tested=0;minimum_delta=float('inf')
    for _ in range(60000):
        e=rng.normal(0,.1,len(v));e-=e.mean();z=di+e
        if np.any(z<=0) or np.any(z>v):continue
        r=.5*np.log2(v/z).sum();minimum_delta=min(minimum_delta,float(r-bits));tested+=1
    assert tested>100 and minimum_delta>=-1e-10
    # High-rate scalar uniform quantization shaping loss:
    # D=Δ²/12 and R≈h(X)-log2Δ versus Gaussian RD.
    gap=.5*math.log2(math.pi*math.e/6)
    assert .254<gap<.255
    # Conditional centroid risk identity verified on an asymmetric cell.
    z=rng.exponential(1.,n);z=z[(z>=.5)&(z<1.5)]
    mu=float(z.mean());d0=float(np.mean((z-1.)**2));d1=float(np.mean((z-mu)**2))
    error=abs((d0-d1)-(mu-1)**2);assert error<1e-12
    result=dict(sample_n=n,gaussian=rows,waterfill=dict(variances=v.tolist(),distortion_budget=d,theta=theta,allocations=di.tolist(),rate_bits=float(bits),feasible_perturbations=tested,min_rate_increase_bits=minimum_delta),uniform_scalar_high_rate_gap_bits=gap,conditional_centroid=dict(conditional_mean=mu,center_mse=d0,centroid_mse=d1,risk_identity_error=error))
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
