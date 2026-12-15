"""Prepare two previously unused installed matplotlib samples for local evaluation.

Matplotlib is optional and not a codec dependency. No source images are copied
to the public repository. Outputs are RGB PNGs under the ignored out/ directory.
"""
import argparse,hashlib,json
from pathlib import Path
from PIL import Image

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sample-dir',type=Path)
    p.add_argument('--out',type=Path,default=Path('out/experiment9/independent_inputs'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    version=None
    if a.sample_dir is None:
        import matplotlib
        a.sample_dir=Path(matplotlib.get_data_path())/'sample_data'
        version=matplotlib.__version__
    samples=[]
    for name in ('grace_hopper.jpg','Minduka_Present_Blue_Pack.png'):
        f=a.sample_dir/name;im=Image.open(f).convert('RGB');original=im.size
        im.thumbnail((384,384),Image.Resampling.LANCZOS)
        dst=a.out/(f.stem+'.png');im.save(dst)
        samples.append(dict(sample=name,original_dimensions=original,evaluated_dimensions=im.size,
                            source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                            rgb_sha256=hashlib.sha256(im.tobytes()).hexdigest()))
    (a.out/'manifest.json').write_text(json.dumps(dict(matplotlib_version=version,samples=samples),indent=2)+'\n')
if __name__=='__main__':main()
