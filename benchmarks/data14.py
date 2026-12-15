"""Pinned AMC14 source manifest; local source files only.

BSDS500: noncommercial research dataset, no redistribution of source files.
Kodak: test only. Exact original Git blob hashes are checked before use.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image

MANIFEST=Path(__file__).resolve().parent/'public_reference/amc14_data_2026-12-15.json'

def load(root,split,limit=None):
    manifest=json.loads(MANIFEST.read_text());out=[]
    for z in manifest['sources']:
        if z['split']!=split:continue
        p=Path(root)/split/z['name'];b=p.read_bytes()
        if len(b)!=z['size'] or hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()!=z['git_blob_sha']:
            raise ValueError('source hash mismatch:'+str(p))
        with Image.open(p) as i:
            i=i.convert('RGB')
            if limit:i.thumbnail((limit,limit),Image.Resampling.LANCZOS)
            x=np.array(i)
        out.append((Path(z['name']).stem,x,dict(z,rgb_sha256=hashlib.sha256(x.tobytes()).hexdigest(),file_sha256=hashlib.sha256(b).hexdigest(),shape=list(x.shape))))
    return out
