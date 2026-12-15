# AMC13 — learned conditional reconstruction

**Experimental research, 2026-12-15.** AMC seeks at least 30% lower complete
file size than AVIF at equivalent fidelity. This stage is not a claim that
the target is achieved. The AF13 and AD13 formats reuse AMC's independent
wavelet symbol stream, not an external image codestream.

## Research basis and independent math checks

Wang et al., [A Theoretical Framework for Rate-Distortion Limits in Learned
Image Compression](https://arxiv.org/html/2601.09254v1) (2026 preprint),
Section III-C/D, separates variance estimation, quantization and conditional
context. Its theoretical Gaussian test-channel and reverse-water-filling
simulation are not actual image files. We independently checked the formulas
rather than transferring the paper's RD claims to AMC.

For independent Gaussian variables, variance v and allocated MSE d, the
optimal rate is R = (1/2) log2(v/d) when d < v, otherwise zero. For a total
distortion budget D, KKT conditions give d_i = min(v_i, theta), with theta
chosen to make their sum D. A forward channel Y = eta X + N, independent
N ~ N(0,d), with eta = sqrt(1-d/v), has variance v, mutual information
R and optimal linear reconstruction eta Y with mean squared error d.
High-rate uniform scalar quantization has a shaping gap of
(1/2) log2(pi e / 6) = 0.2546143 bits per scalar under the applicable
Gaussian/high-rate assumptions. This is not an achievable finite-image
byte saving by itself.

Our [numerical check](../benchmarks/theory13.py) uses 500,000 Gaussian
samples per case: analytical mutual information 2.000000, 0.792481,
0.096323 bits versus empirical Gaussian estimates 1.998888, 0.792445,
0.095808. Reverse water-filling for variances [0.1, 0.5, 1, 3, 8, 16] and
D=5 produces theta=1.1333333 and R=4.0216229 bits; none of the 3,766
random feasible perturbations lowered the objective. This is a numerical
sanity check, not a proof by sampling; the KKT derivation is the proof.
Results are in [theory JSON](../benchmarks/public_reference/amc13_theory_2026-12-15.json).

Li et al., [Turbo principles meet compression](https://doi.org/10.1016/j.jvcir.2025.104643)
(JVCIR, January 2026), motivates viewing quantization noise as a channel and
cooperative reconstruction. Ye et al., [Variable-rate learned image compression
with integer-arithmetic-only inference](https://doi.org/10.1016/j.jvcir.2025.104634)
(December 2025), motivates fixed integer-weight reconstruction across rates.
We used these articles' abstracts and, for Wang et al., the HTML paper's
theoretical sections; AMC does not reproduce their architectures, results, or
training. AF13 and AD13 are distinct experimental algorithms.

## Algorithms

**AF13** is a quantizer-conditioned, phase-aware residual regression. Let
X be source RGB, Y the decoded RGB, q the encoded quantizer, and F(Y,q) a
49-element integer feature vector: bias q plus 16 spatial differences in each
of three integer components (rounded luminance, R-G, B-G), clipped to ±6q.
Replicated image boundaries are used. The component vectors are assigned to
12 contexts: four wavelet grid phases times three decoded luma activity bins.
For each context c, we solve the ridge normal equation on training samples,

    W_c = (F_c^T F_c + lambda N_c I)^(-1) F_c^T (X-Y)_c

where both features and residual are normalized by q for fitting. Integer
weights use Q12 precision. Decode computes F W by exact int64 arithmetic,
multiplies by the packet's strength in quarter units, rounds signed values
symmetrically, clips correction to ±2q, adds to Y and clips to 8-bit RGB.
Original alpha is preserved. This is a deterministic residual filter, not
an image generator. It is nonlinear through context selection and clipping.

**AD13** instead estimates the conditional cell centroid in the latent domain.
Let Z be the source coefficient divided by its known scalar quantizer step,
K the decoded nonzero integer, C context formed from quantizer type, luma vs
chroma, orientation, scale, magnitude and parent magnitude. Define
T = sign(K) Z - |K|. The minimizer of conditional squared error for correction
a is E[T | C, K != 0], because

    E[(T-a)^2 | C] = Var(T | C) + (E[T | C]-a)^2.

We estimate a with a regularized mean S/(N+p) (p zero-mean pseudocount),
quantize it to Q12, and reconstruct
step * (K + sign(K) * a * strength/4).
The correction is capped at ±0.75 quantizer units, so zero coefficients stay
zero and nonzero signs are preserved. Coarse LL is unchanged. Latent
centroid MSE is not equivalent to RGB MSE for a biorthogonal transform:
synthesis couples coefficient errors, rounding and clipping. Therefore
all file decisions require measured decoded RGB quality. The AF13 and AD13
digest-checked fixed weights may be normative decoder assets, or embedded
as compressed table bytes in each file. AF13 model is 3,528 raw bytes
(1,726 compressed); AD13 576 raw (453 compressed). Framing adds 50 bytes
to either. Fixed and embedded variants are reported separately.

## Data split and reproducibility

All eleven pinned scikit-image files were fetched from
[scikit-image v0.25.2/skimage/data](https://github.com/scikit-image/scikit-image/tree/v0.25.2/skimage/data).
The image sources and credits are described in the
[scikit-image data documentation](https://scikit-image.org/docs/stable/api/skimage.data.html).
Each Git blob SHA was checked before use. No original image or compressed
image sample is redistributed here. Resized longest dimension <=384 pixels,
Pillow LANCZOS, converted to RGB.

| Split | Source files |
|---|---|
| Train (6) | coffee, chelsea, brick, grass, gravel, hubble_deep_field |
| Validation (2) | rocket, moon |
| Source-disjoint test (3) | astronaut, camera, coins |
| Reused v0.12 controls (4) | Grace Hopper, Minduka package, sklearn china, flower |

The split is source-disjoint, not merely patch-disjoint. It is small, includes
grayscale textures/scientific images, and is not Kodak/CLIC/Tecnick or a
third-party blind test. The training scripts never load the test source pixels.

Training used q=[4,8,12,18,28,40], wave_mix, wave_adapt, wave_mix_420.
AF13 fitted 2,700,000 sampled pixels across 108 source/settings, selecting
ridge 1.0 from [0.001,0.01,0.05,0.2,1] by validation relative MSE.
It was **worse** than unfiltered validation reconstruction by 0.8888% mean
relative MSE (strength 4). AD13 fitted 7,142,259 nonzero coefficient samples
across the same source/settings, selecting pseudocount 256 and quarter-strength
6 by validation relative MSE. The table reduced training normalized
nonzero coefficient SSE by 0.5851% (unit strength), validation decoded mean
relative RGB MSE by 0.5313% (selected strength).
Counts, source hashes, settings, validation candidates and model hashes are
published in the `amc13_*training*` and `amc13_ad_validation*` JSON files.

```sh
make build
# Put the 11 exact source files in local_data/amc13 (see train13.DATA).
OPENBLAS_NUM_THREADS=1 python benchmarks/train13.py --data local_data/amc13 --out out/af13
OPENBLAS_NUM_THREADS=1 python benchmarks/train13_latent.py --data local_data/amc13 --out out/ad13
python benchmarks/theory13.py --out out/theory13.json
python codec/amc13_auto.py encode input.png output.amc --target 40
python codec/amc13_auto.py decode output.amc decoded.png
# --fixed-models opts into released, digest-matched decoder weights.
make test
```

The training implementation uses NumPy CPU; no M5 Max GPU benchmark was
performed. Fixed-point AF13 residual arithmetic was independently tested,
but AD13 and the underlying CDF 9/7 synthesis use float64. Linux tests passed
37 with one Apple Silicon-only MLX skip (38 total). No production decoder
security audit or cross-platform pixel exactness guarantee is claimed.

## Real-file comparison against AVIF

Reconstructed three 384-pixel-long-side source-disjoint images and four
reused v0.12 controls. The AVIF baseline was **220 actual libaom speed-0
settings**, both 4:4:4 and 4:2:0, with actual quality and sizes checked.
Targets are RGB PSNR floors (35/40/45 dB), not exactly matched PSNR or
BD-rate; SSIM is also recorded. For AMC there are 367 recorded AF13 grid
settings; 154 recorded AD13 grid settings from three complete image runs.
The AD13 evaluation was launched concurrently with AVIF reuse; waiting for
AVIF timed out on four images. All selected AD13 candidate files had
already been materialized. We recovered and independently decoded them;
the unsaved grid settings for those four images are not claimed. The
canonical AF13 run supplies the completed AVIF grid for all seven images.
The rerun code now requires AVIF results to be complete before reuse.

| Quality floor | AMC wave/AF13/AD13 family, fixed | Same family, embedded | AVIF | Fixed total ratio |
|---|---:|---:|---:|---:|
| 35 dB | 96,530 | 96,545 | 83,288 | 1.1590 |
| 40 dB | 181,327 | 181,327 | 166,336 | 1.0901 |
| 45 dB | 301,720 | 301,720 | 325,205 | 0.9278 |

These are bytes over seven images and a restricted three-wave-profile family,
not all AMC profiles. At 40 dB both learned alternatives improved **0/7**
wave-family minima; fixed and embedded selection kept the base. At 35 dB
one fixed-model candidate reduced its own base minimum 15 bytes
(4,090 -> 4,075, 0.37%) on the product image, but embedded variants did not
improve any minimum. Neither learned model improved a 45 dB minimum.
The 45 dB size advantage above already existed in the wave baseline;
the geometric mean size ratio is 1.0538 (worse than AVIF), despite the
aggregate-byte advantage. No 30% result.

| Source-disjoint test, 40 dB | AMC wave family bytes | AVIF bytes |
|---|---:|---:|
| astronaut | 35,459 | 30,317 |
| camera | 19,768 | 16,734 |
| coins | 25,185 | 18,766 |
| Total | 80,412 | 65,817 |

Over source-disjoint tests the wave family was 22.17% larger in total bytes
and 22.85% larger by geometric mean. Over the four reused v0.12 images the
prior full family minima remain unchanged at 98,313 bytes vs AVIF 100,519
(2.19% smaller total, 17.56% larger geometric mean). The learned models did
not improve any of those four prior minima.

The exact internal symbol-stream comparisons (with a new wrapper/model)
show AF13 PSNR increased in 101/169 pairs, mean +0.017754 dB (63 decreases,
5 ties); AD13 increased in 166/168 pairs, mean +0.034071 dB (two decreases).
This is same-base-stream quality, **not same-file-size quality**; 50 bytes
of framing and, in embedded mode, model costs are included in the file
comparison. The gain is too small to offset overhead or allow a coarser
integer quantization setting in the selected 40 dB files.
[Full summary and hashes](../benchmarks/public_reference/experiment13_summary_2026-12-15.json)
and per-image `amc13_af_*`, `amc13_ad_*` JSONs are published.

```sh
# Complete AF/AVIF run before AD uses its materialized AVIF files.
OPENBLAS_NUM_THREADS=1 python benchmarks/experiment13.py --data local_data/amc13 --out out/af_eval --model codec/amc13_model.json --workers 7 --speed 0
OPENBLAS_NUM_THREADS=1 python benchmarks/experiment13.py --data local_data/amc13 --out out/ad_eval --model codec/amc13_latent_model.json --workers 5 --speed 0 --family ad --reuse-avif out/af_eval
python benchmarks/report13.py --af out/af_eval --ad out/ad_eval --out out/report13
```

The `recover13.py` script permits independent remeasurement of actual files
if a run is interrupted. It cannot reconstruct unsaved trial metadata.

### Broader AMC12 control at 40 dB

Additional scalar/AR12-parent actual-file searches on the three fresh images
reduce the retained (non-learned) astronaut minimum to 34,493 bytes; the
other two minima are unchanged. The extended AMC family on fresh images is
79,446 vs 65,817 AVIF bytes (+20.71% total, +21.73% geometric mean, 0/3 wins).
With the four prior v0.12 minima retained, all seven total 177,759 vs
166,336 (+6.87%; +19.33% geometric mean, 2/7 wins, zero >=30% wins).
This extended set is still not an exhaustive search over every AMC mode.

```sh
python benchmarks/control13.py --data local_data/amc13 --out out/amc12_controls
python benchmarks/report13.py --af out/af_eval --ad out/ad_eval --out out/report13 --controls out/amc12_controls/summary.json
```

[Additional controls](../benchmarks/public_reference/amc13_amc12_controls_2026-12-15.json).
The evidence favors moving effort from small after-the-fact correction to a
larger source-disjoint natural-photo dataset and joint quantized
analysis/synthesis/context-rate training, with protected detail and real
codestream rate in the objective/selection. No M5 Max GPU result or claim
that such training will guarantee the 30% target.
