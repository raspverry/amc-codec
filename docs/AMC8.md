# AMC8 — adaptive spatial rate–distortion competition

[한국어](AMC8.ko.md)

## Motivation

A single transform and quantizer may waste bits on images containing very different spatial statistics. Blard et al., [Spatial Competition for Low-Complexity Learned Image Compression](https://arxiv.org/abs/2605.13243) (2026), motivates tile-wise model competition. Its reported savings are relative to the authors' comparison codec, not evidence that AMC beats AVIF. AMC8 is an independent, non-neural experiment: a binary partition can compete with an unsplit tile, and every candidate is a fully encoded, decoded AMC stream or a compact directional surface representation.

## Model and optimization

For RGB source samples (x) and reconstructed samples (\hat{x}), the integer error (D=\sum_i(x_i-\hat{x}_i)^2) is additive over disjoint regions. If the requested RGB PSNR floor is (P) over (N=3HW) samples, the exact integer budget is

```
D <= floor(N * 255^2 * 10^(-P/10)).
```

For each tile, evaluate constant RGB, a bilinear surface, quantized bilinear residual, lossless Zstandard RGB and a fixed set of existing AMC5/AMC7 modes. Each option has actual encoded bytes and exact decoded integer SSE. The bilinear surface is fitted from a strided sample by a separable-coordinate least-squares design matrix; four corner vectors are transmitted as signed 16-bit integers. Decoding uses integer interpolation, clipping and a defined half-up rounding convention. The residual uses a quantization step and a lossless Zstandard packet; q=1 permits exact reconstruction.

If a tile is split along its longest eligible dimension, combine child candidates:

```
R(parent) = 1 + R(left) + R(right)
D(parent) = D(left) + D(right)
```

The split marker byte is included, as are all leaf markers and lengths. Discard any candidate dominated in bytes and SSE; dominance is safe because both costs are additive. With no frontier cap, this enumerates the exact optimum **within the specified finite candidate set and fixed midpoint split tree**, not across arbitrary codecs or partitions. The default frontier cap of 64 uses evenly distributed frontier indices and is an approximation. Root-only candidates are also retained as a fallback when choosing the final stream. Root and spatial search apply a 35 dB local leaf quality floor; it is not a semantic protection guarantee.

The 25-byte outer header and optional lossless alpha payload are additional costs; both are counted in final file length. No AVIF or other external image codestream is encapsulated.

## Format and implementation

- Header: little-endian magic `AMC8`, width, height, channels, tree bytes, alpha bytes, body CRC32.
- Prefix tree: flat RGB, four signed-int16 corner vectors, length-prefixed AMC5/7 stream, horizontal/vertical midpoint split, length-prefixed lossless RGB or quantized surface residual.
- The decoder does not fit the model or perform search. All weights, quantizers, tags and compressed payloads needed to reconstruct the image are transmitted.
- Alpha is separately compressed losslessly.
- Experimental reference decoder; trusted input only. The existing nested modes and dependency versions still require cross-platform numerical validation and production hardening.

## Reproduce

```sh
make test
python codec/amc8.py encode input.png output.amc --psnr 40 --depth 2
python codec/amc8.py decode output.amc decoded.png
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/experiment8.py --avif --speed 0 --min-side 48 --out out/amc8_synthetic
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/experiment8.py --input-dir private_data --avif --speed 0 --out out/amc8_local
```

The test suite checks finite Pareto optimization against brute force, the exact split size on a two-color fixture, measured SSE, alpha preservation, corruption detection and nested decoding. Benchmarking uses actual complete files at RGB PSNR floors 35/40/45 dB and reports SSIM, time and leaf count. Neither PSNR nor SSIM alone proves perceptual equivalence.
