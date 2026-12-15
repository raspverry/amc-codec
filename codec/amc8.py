"""AMC8: deterministic spatial rate-distortion competition over complete tile streams.

Experimental format. Every byte (including leaf tags, lengths, split tags, and
outer header) counts. Candidate search is encoder-only; decode needs no model.
"""
import argparse
from dataclasses import dataclass
import math
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
import zstandard as zs

import amc as a1
import amc5
import amc7

HEADER = struct.Struct('<4sIIBIII')  # magic, w, h, channels, tree bytes, alpha bytes, CRC
U32 = struct.Struct('<I')
MAX_DEPTH = 8
MODES = ((amc5, 'wave_mix'), (amc5, 'wave_guide420'),
         (amc5, 'bandklt_rd'), (amc5, 'poly_mix'),
         (amc7, 'wave_context_adapt_420'))
QUICK_Q = (4, 8, 12, 20, 32, 56)
# Child region choice is encoded explicitly. No image-dependent heuristics at decode.
FLAT, SURFACE, LEGACY, HORIZONTAL, VERTICAL, RAW, RESIDUAL = range(7)


@dataclass(frozen=True)
class Point:
    sse: int
    body: bytes
    leaves: int = 1
    min_psnr: float = math.inf

    @property
    def size(self):
        return len(self.body)


def sse(x, y):
    d = x.astype(np.int32) - y.astype(np.int32)
    return int(np.sum(d * d, dtype=np.int64))


def psnr(err, samples):
    return math.inf if err == 0 else 10 * math.log10(65025 * samples / err)


def limit(db, n):
    return math.floor(65025 * n / 10 ** (db / 10))


def frame(tag, b):
    return bytes([tag]) + U32.pack(len(b)) + b


def pack_z(x):
    return zs.ZstdCompressor(level=9).compress(np.ascontiguousarray(x).tobytes())


def unpack_z(b, shape, dtype):
    dtype = np.dtype(dtype)
    n = math.prod(shape) * dtype.itemsize
    if zs.frame_content_size(b) != n:
        raise ValueError('zstd size')
    raw = zs.ZstdDecompressor().decompress(b, max_output_size=n)
    if len(raw) != n:
        raise ValueError('zstd output size')
    return np.frombuffer(raw, dtype).reshape(shape)


def corners(x):
    # Fit four corner samples using a separable least-squares bilinear model.
    # Use strided samples for speed, include endpoints and handle singleton axes.
    h, w, _ = x.shape
    ys = np.unique(np.linspace(0, h - 1, min(h, 48)).astype(int))
    xs = np.unique(np.linspace(0, w - 1, min(w, 48)).astype(int))
    u = xs / max(w - 1, 1)
    v = ys / max(h - 1, 1)
    uu, vv = np.meshgrid(u, v)
    A = np.stack(((1-uu)*(1-vv), uu*(1-vv), (1-uu)*vv, uu*vv), -1)
    coef = np.linalg.lstsq(A.reshape(-1, 4),
                          x[ys[:, None], xs[None, :]].reshape(-1, 3), rcond=None)[0]
    return np.clip(np.rint(coef), -512, 767).astype('<i2')


def surface(c, h, w):
    c = c.astype(np.int64)
    X, Y = max(w-1, 1), max(h-1, 1)
    u = np.arange(w, dtype=np.int64)[None, :, None]
    v = np.arange(h, dtype=np.int64)[:, None, None]
    z = ((X-u)*(Y-v)*c[0] + u*(Y-v)*c[1] + (X-u)*v*c[2] + u*v*c[3])
    return np.clip((z + X*Y//2)//(X*Y), 0, 255).astype(np.uint8)


def pareto(points, cap=64):
    """Drop dominated points; optionally bound the frontier with uniform frontier-index sampling.

    cap=None retains the exact discrete frontier. The bounded approximation
    always retains both endpoints; it is NOT a proof of a global optimum.
    """
    out = []
    for p in sorted(points, key=lambda p: (p.size, p.sse, p.leaves)):
        if not out or p.sse < out[-1].sse:
            out.append(p)
    if cap is None or len(out) <= cap:
        return out
    # Keep evenly spaced positions on the monotone discrete frontier.
    idx = np.unique(np.rint(np.linspace(0, len(out)-1, cap)).astype(int))
    return [out[i] for i in idx]


def leaf_candidates(x, q_values, modes, local_floor):
    h, w, _ = x.shape
    result = []

    def add(body, y):
        err = sse(x, y)
        d = psnr(err, x.size)
        if d >= local_floor:
            result.append(Point(err, body, min_psnr=d))

    flat = np.rint(x.mean((0, 1))).astype(np.uint8)
    add(bytes([FLAT]) + flat.tobytes(), flat[None, None, :])
    c = corners(x)
    base = surface(c, h, w)
    add(bytes([SURFACE]) + c.tobytes(), base)
    diff = x.astype(np.int16) - base.astype(np.int16)
    for q in (1, 2, 3, 4, 6, 8, 12, 16, 24):
        k = np.rint(diff / q).astype('<i2')
        y = np.clip(base.astype(np.int32) + q*k.astype(np.int32), 0, 255).astype(np.uint8)
        # q=1 needs int16; q>2 fits signed int8; q=2 can reach +128.
        k = k.astype(np.int8) if q >= 3 else k
        add(frame(RESIDUAL, bytes([q]) + c.tobytes() + pack_z(k)), y)
    add(frame(RAW, pack_z(x)), x)
    for module, mode in modes:
        for q in q_values:
            b = module.encode(x, q, mode)
            add(frame(LEGACY, b), module.decode(b))
    return result


def search(x, *, depth=2, min_side=80, q_values=QUICK_Q,
           modes=MODES, local_floor=35., cap=64):
    """Return (root-only frontier, spatial frontier), both with real body bytes."""
    if x.ndim != 3 or x.shape[2] != 3 or x.dtype != np.uint8:
        raise ValueError('RGB uint8')
    if not 1 <= x.shape[0]*x.shape[1] <= a1.MAX_PIXELS:
        raise ValueError('image dimensions')
    if not 0 <= depth <= MAX_DEPTH or min_side < 1 or (cap is not None and cap < 2):
        raise ValueError('search parameters')

    def visit(tile, d):
        h, w, _ = tile.shape
        leaf = pareto(leaf_candidates(tile, q_values, modes, local_floor), cap)
        choices = list(leaf)
        if d:
            # Longest available axis; explicit split tags and aligned halves.
            if w >= 2*min_side and (w >= h or h < 2*min_side):
                tag, l, r = VERTICAL, tile[:, :w//2], tile[:, w//2:]
            elif h >= 2*min_side:
                tag, l, r = HORIZONTAL, tile[:h//2], tile[h//2:]
            else:
                return leaf, leaf
            a, b = visit(l, d-1)[1], visit(r, d-1)[1]
            # Prune combinations by numerical (bytes,SSE) first, avoiding
            # materializing thousands of large redundant byte strings.
            combinations = sorted((1+p.size+q.size, p.sse+q.sse, i, j)
                                  for i,p in enumerate(a) for j,q in enumerate(b))
            best = math.inf
            for _, err, i, j in combinations:
                if err < best:
                    p, q = a[i], b[j]
                    choices.append(Point(err, bytes([tag])+p.body+q.body,
                                         p.leaves+q.leaves, min(p.min_psnr,q.min_psnr)))
                    best = err
        return leaf, pareto(choices, cap)

    return visit(x, depth)


def select(front, target, samples):
    budget = limit(target, samples)
    return min((p for p in front if p.sse <= budget), key=lambda p: p.size)


def wrap(x, point):
    h,w,c = x.shape
    alpha = pack_z(x[...,3]) if c == 4 else b''
    body = point.body + alpha
    return HEADER.pack(b'AMC8',w,h,c,len(point.body),len(alpha),zlib.crc32(body)) + body


def encode(x, target=40., **kwargs):
    if x.ndim != 3 or x.shape[2] not in (3,4) or x.dtype != np.uint8:
        raise ValueError('RGB(A) uint8')
    rgb = x[...,:3]
    root, front = search(rgb, **kwargs)
    return wrap(x, select(pareto(root+front, None), target, rgb.size))


def decode(b):
    if len(b) < HEADER.size:
        raise ValueError('short header')
    magic,w,h,c,nt,na,crc = HEADER.unpack_from(b)
    if magic != b'AMC8' or w*h < 1 or w*h > a1.MAX_PIXELS or c not in (3,4):
        raise ValueError('header')
    body = b[HEADER.size:]
    if len(body) != nt+na or nt == 0 or (c == 3 and na) or (c == 4 and not na) or zlib.crc32(body) != crc:
        raise ValueError('length or CRC')
    tree = body[:nt]

    def take(p,n):
        if n < 0 or p+n > len(tree):
            raise ValueError('truncated tree')
        return tree[p:p+n], p+n

    def visit(p,h,w,d):
        t,p = take(p,1)
        tag = t[0]
        if tag == FLAT:
            raw,p = take(p,3)
            return np.broadcast_to(np.frombuffer(raw,np.uint8),(h,w,3)).copy(),p
        if tag == SURFACE:
            raw,p = take(p,24)
            return surface(np.frombuffer(raw,'<i2').reshape(4,3),h,w),p
        if tag in (HORIZONTAL, VERTICAL):
            if d >= MAX_DEPTH or (tag == HORIZONTAL and h < 2) or (tag == VERTICAL and w < 2):
                raise ValueError('invalid split')
            if tag == HORIZONTAL:
                a,p = visit(p,h//2,w,d+1)
                z,p = visit(p,h-h//2,w,d+1)
                return np.concatenate((a,z),0),p
            a,p = visit(p,h,w//2,d+1)
            z,p = visit(p,h,w-w//2,d+1)
            return np.concatenate((a,z),1),p
        if tag not in (LEGACY, RAW, RESIDUAL):
            raise ValueError('tile tag')
        raw,p = take(p,4)
        raw,p = take(p,U32.unpack(raw)[0])
        if tag == RAW:
            return unpack_z(raw,(h,w,3),'u1'),p
        if tag == RESIDUAL:
            if len(raw) < 26 or raw[0] not in (1,2,3,4,6,8,12,16,24):
                raise ValueError('residual header')
            q = raw[0]
            base = surface(np.frombuffer(raw[1:25],'<i2').reshape(4,3),h,w)
            k = unpack_z(raw[25:],(h,w,3),'i1' if q >= 3 else '<i2')
            return np.clip(base.astype(np.int32)+q*k.astype(np.int32),0,255).astype(np.uint8),p
        # Restrict nested codecs and verify their declared dimensions before decoding.
        if len(raw) < amc5.HEAD.size or raw[:4] not in (b'AMC5',b'AMC7'):
            raise ValueError('legacy leaf')
        _,lw,lh,lc,*_ = amc5.HEAD.unpack_from(raw)
        if (lh,lw,lc) != (h,w,3):
            raise ValueError('leaf dimensions')
        y = (amc5 if raw[:4] == b'AMC5' else amc7).decode(raw)
        return y,p

    rgb,p = visit(0,h,w,0)
    if p != nt:
        raise ValueError('trailing tree')
    if c == 4:
        rgb = np.concatenate((rgb,unpack_z(body[nt:],(h,w,1),'u1')),-1)
    return rgb


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest='op',required=True)
    e = s.add_parser('encode')
    d = s.add_parser('decode')
    for sub in (e,d):
        sub.add_argument('input',type=Path)
        sub.add_argument('output',type=Path)
    e.add_argument('--psnr',type=float,default=40)
    e.add_argument('--depth',type=int,default=2)
    e.add_argument('--min-side',type=int,default=80)
    a = p.parse_args()
    if a.op == 'encode':
        im = Image.open(a.input)
        x = np.asarray(im.convert('RGBA' if 'A' in im.getbands() else 'RGB'))
        a.output.write_bytes(encode(x,a.psnr,depth=a.depth,min_side=a.min_side))
    else:
        Image.fromarray(decode(a.input.read_bytes())).save(a.output)


if __name__ == '__main__':
    cli()
