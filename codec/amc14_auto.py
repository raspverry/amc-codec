"""Quality-floor candidate selector for the AR12/AV14/AP14/AQ14 branch."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import amc12_rd as ar,amc14 as av,amc14_alloc as aq,amc14_pattern as ap

def decode(b,model=None):
    tag=b[:4]
    if tag==b'AV14':return av.decode(b,model)
    if tag==b'AQ14':return aq.decode(b)
    if tag==b'AP14':return ap.decode(b)
    if tag==b'AR12':return ar.decode(b)
    raise ValueError('AMC14 magic')

def encode(x,target=40.,embedded=True,stats=None):
    base=ar.encode(x,target);parent=ar.recode(base)
    model=av.load_model()
    options=[parent,ap.recode(parent),aq.refine(x,base,target)]
    for mixed in (False,True):
        options.append(av.refine(x,base,target,model,embedded,mixed=mixed))
    lim=65025*10**(-target/10)
    for b in sorted(options,key=len):
        y=decode(b,model)
        if float(np.mean((x[...,:3].astype(float)-y[...,:3])**2))<=lim and (x.shape[-1]==3 or np.array_equal(x[...,3],y[...,3])):
            if stats is not None:stats.update(candidate_bytes=[len(z) for z in options],selected_bytes=len(b),selected_magic=b[:4].decode())
            return b
    raise ValueError('AMC14 quality floor')

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='op',required=True)
    for op in ('encode','decode'):
        a=s.add_parser(op);a.add_argument('input',type=Path);a.add_argument('output',type=Path)
        if op=='encode':a.add_argument('--target',type=float,default=40);a.add_argument('--fixed-model',action='store_true')
    a=p.parse_args()
    if a.op=='encode':
        im=Image.open(a.input);x=np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'));a.output.write_bytes(encode(x,a.target,not a.fixed_model))
    else:Image.fromarray(decode(a.input.read_bytes())).save(a.output)
if __name__=='__main__':main()
