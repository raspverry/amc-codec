# AMC8 — adaptive spatial rate–distortion competition

[한국어](AMC8.ko.md)

## Motivation

A single transform and quantizer may waste bits on images containing very different spatial statistics. Blard et al., [Spatial Competition for Low-Complexity Learned Image Compression](https://arxiv.org/abs/2605.13243) (2026), motivates tile-wise model competition. Its reported savings are relative to the authors' comparison codec, not evidence that AMC beats AVIF. AMC8 is an independent, non-neural experiment: a binary partition can compete with an unsplit tile, and every candidate is a fully encoded, decoded AMC stream or a compact directional surface representation.

## Model and optimization

For RGB source samples x and reconstructed samples y, the integer error `D = sum_i (x_i - y_i)^2` is additive over disjoint regions. If the requested RGB PSNR floor is P over N = 3HW samples, the exact integer budget is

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

## Measured results — 2026-12-15

Nine reused development images; fixed depth 2, minimum tile side 80, five legacy modes, q grid 4/8/12/20/32/56, local 35 dB floor. The root-only and spatial alternatives use the same available leaf candidates and full AMC8 file accounting. All 54 selected files (three quality floors × two alternatives × nine images) were independently decoded again; byte counts, SHA-256, PSNR and SSIM were verified.

| RGB PSNR floor | Images improved by splitting | Geometric mean reduction vs AMC8 root only | Total bytes reduction |
|---|---:|---:|---:|
| 35 dB | 2/9 | 2.46% | 4.64% |
| 40 dB | 7/9 | 7.40% | 6.04% |
| 45 dB | 4/9 | 5.81% | 6.87% |

At 40 dB: AMC8 total 369,998 bytes; its own root-only baseline 393,787. The earlier retained AMC family total is 330,567 bytes and the earlier AVIF baseline total is 330,964 bytes. AMC8 alone is 35.27% larger by geometric mean than that AVIF reference and improves **0/9** existing AMC family minima. Retaining earlier modes preserves the prior family geometric-mean saving of 4.47% (total-byte saving 0.12%); this is not a new gain. Six earlier AVIF selections used encoder speed 0 and three used speed 2; this development comparison reuses those results. The median AMC8 search time was 59.2 seconds per image under concurrent CPU workload, not a production latency measurement.

Fresh AVIF libaom speed-0, full-range 4:4:4 and 4:2:0 quality sweep and threshold refinement on the three deterministic public synthetic inputs:

| Synthetic image | RGB PSNR floor | AVIF bytes | AMC8 bytes | AVIF PSNR / AMC8 PSNR |
|---|---:|---:|---:|---|
| Smooth | 40 | 381 | 50 | 43.32 / 53.59 |
| Graphic | 40 | 511 | 543 | 41.36 / lossless |
| Texture | 40 | 15,125 | 15,311 | 40.28 / 41.20 |
| Smooth | 45 | 405 | 50 | 45.22 / 53.59 |
| Graphic | 45 | 580 | 543 | 45.60 / lossless |
| Texture | 45 | 24,225 | 20,381 | 45.21 / 46.93 |

All 18 selected AMC8 synthetic streams were independently decoded and checked. These are small generated fixtures, not natural-image generalization; the threshold comparison does not enforce exact PSNR or perceptual equivalence. The simple midpoint policy, limited leaf-mode set (notably excluding earlier palette and surface variants), coarse q grid and expensive nested complete headers may explain the gap. Ablation supports conditional spatial allocation, but the experiment **does not meet the 30% research target**.

Aggregate private-development results and full public synthetic settings are in [experiment8 aggregate](../benchmarks/public_reference/experiment8_aggregate_2026-12-15.json) and [experiment8 synthetic](../benchmarks/public_reference/experiment8_synthetic_2026-12-15.json). Original private inputs, their names, streams and per-image data are not published.
