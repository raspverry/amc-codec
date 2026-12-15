# AMC9 — learned nonlinear predictive lifting

[한국어](AMC9.ko.md)

## Research direction

The 2026 papers [Tree-Structured Vector Quantization for Efficient and Progressive Image Compression](https://arxiv.org/abs/2609.03641), [Efficient Learned Image Compression without Entropy Coding](https://arxiv.org/abs/2605.23323) and [A Theoretical Framework for Rate-Distortion Limits in Learned Image Compression](https://arxiv.org/abs/2601.09254) motivate coarse-to-fine reconstruction, dependency reduction and explicit rate–distortion accounting. Their results are not AMC results or equivalent-PSNR AVIF comparisons. AMC9 uses neither their architectures nor pretrained weights; it is a separate small-scale, fidelity-oriented experiment. It uses entropy coding, not the entropy-free approach.

## Reversible lifting and distortion

Edge-pad an odd-sized RGB image, and let a, b, c, d be the four pixel vectors in a 2×2 block. Compute exactly in integers:

```
u=b-a; t=d-c
l=a+floor(u/2); k=c+floor(t/2)
V=k-l; D=t-u
L=l+floor(V/2); H=u+floor(D/2)
```

The inverse is obtained by subtraction of the lifting updates, then addition of the detail differences. The unquantized round-trip is exact. L is a lowpass RGB image with one-quarter spatial samples; H, V, D describe horizontal, vertical and mixed details. For the corresponding *real-valued* linear Haar equations, the squared sample error per block is

```
SSE = 4 eL² + eH² + eV² + eD²/4.
```

This follows by expanding four inverse equations; cross terms cancel. The test suite verifies this identity numerically and separately verifies exact integer round trips, including singleton axes. The integer lifting floors, clipping and odd-size padding mean the continuous formula is a diagnostic only, not exact reconstructed-image distortion. The benchmark always measures actual RGB SSE/PSNR.

## Learned synthesis

The lowpass image L is encoded by existing AMC5 wave_mix and decoded before prediction: the encoder and decoder use the same lowpass reconstruction. Analytic prediction uses centered neighboring gradients for H and V and the mixed finite difference for D. The learned correction is a fully trained 24 → 24 → 9 ReLU neural network: eight neighboring RGB differences are the 24 inputs, and nine detail corrections are the outputs. Both layers and biases are upgraded using Adam on generated training pairs; the model is not fitted to benchmark photographs.

Inference uses signed Q10 int16 weights, int64 accumulations, specified symmetric rounding and bounded correction. Every learned file embeds its own complete compressed model (1,188 bytes for the frozen reference); non-learned alternatives omit it. Learned prediction is **not** assumed faithful: the source detail minus the decoded prediction is coded as an explicit residual. Residual RGB vectors use reversible YCoCg, scalar quantization and signed integer packets. The mixed detail gets a 2q step for q>1, motivated by the real-valued error identity, not guaranteed optimal. Three reconstruction-identical entropy packet alternatives are tested per quantized detail set: context-coded direct symbols, reversible 5/3 transform of the integer symbols and Zstandard. The smallest actual packet including tag wins.

Three ablations are provided:
- zero: no detail prediction;
- analytic: deterministic gradient predictor without transmitted learned parameters;
- learned: analytic plus trained nonlinear correction with full parameter bytes.

The reference model is trained on 24 procedural images (72,000 sampled training vectors); eight new images from a different RNG seed (24,000 vectors) form model validation. The training and validation sources do not contain reused photographs or the subsequent generated test seed. This is a small synthetic training experiment, not a production learned analysis/synthesis codec. Statistical gains may not generalize to real photos.

## Format

36-byte little-endian header: magic, dimensions, channels, prediction mode, base quantizer, detail quantizer, base/model/detail/alpha byte lengths and CRC32. It is followed by the complete AMC5 lowpass stream, optional compressed Q10 parameters, detail packet and optional lossless alpha. No AVIF or external image stream is encapsulated. The neural inference and lifting are integer, but the nested legacy AMC5 transform still uses floating point; full cross-platform bit-exactness and production decoding hardening are not established.

## Reproduction

```sh
make test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/train9.py
python codec/amc9.py encode input.png output.amc --mode learned --base-q 3 --q 4 --model benchmarks/public_reference/amc9_model_q10_2026-12-15.json
python codec/amc9.py decode output.amc decoded.png
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/experiment9.py --public --avif --speed 0 --model benchmarks/public_reference/amc9_model_q10_2026-12-15.json --out out/amc9_public
# Optional matplotlib 3.10.8 installed-sample comparison (no assets included):
python benchmarks/prepare9.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/experiment9.py --input-dir out/experiment9/independent_inputs --avif --speed 0 --model benchmarks/public_reference/amc9_model_q10_2026-12-15.json --out out/amc9_independent
```

The frozen model JSON contains the exact Base64-encoded compressed packet, SHA-256 and training/validation metrics. A retraining run may differ numerically on another platform; the frozen packet is sufficient for reproduction. The two optional installed sample assets are not included in this repository. Matplotlib is optional; the main codec dependencies do not change.

## Rate-proxy training ablation

The first MSE-trained model improves held-out *detail prediction* MSE only from 38.2505 to 38.1026, not total image rate. We therefore train a second model on the same split, architecture, seed and number of optimization steps. For normalized error e and s=2/64, it minimizes the smooth penalty

```
L(e) = (s/2) log(1+(e/s)^2) + 0.05 e²
dL/de = s e/(s²+e²) + 0.1 e.
```

This is a log-magnitude rate proxy with a small squared-error term, **not** an exact entropy or rate–distortion objective. It additionally applies L1 parameter regularization and rounds Q10 weights to multiples of 8. The loss and weight processing are changed together, so this experiment cannot attribute changes independently. The new frozen packet is 199 bytes (83.25% smaller than 1,188); validation detail MSE is 37.9578 and the validation log-proxy decreases from 1.06734 to 1.05387 versus analytic prediction (1.26%). These are prediction diagnostics only.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/train9.py --objective rate --out out/experiment9/rate_model.bin
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/experiment9.py --public --modes learned --model benchmarks/public_reference/amc9_rate_model_q10_2026-12-15.json --out out/amc9_rate_public
```

The decoder format is unchanged; every learned stream contains its full selected model.

## Actual measurements — 2026-12-15

1,013 actual AMC9 encode/decode configurations (761 initial + 252 rate-proxy), 246 fresh AVIF libaom speed-0 settings across six generated and two installed samples. All 204 selected AMC9 files across 35/40/45 dB, both model runs and ablations were independently re-decoded; SHA-256, length, PSNR and SSIM were verified. The nine reused development images have the earlier mixed-speed AVIF selections (six speed 0, three speed 2), not newly encoded baselines.

At PSNR ≥40 dB, the nine development images yielded:

| Comparison | Geometric mean size change | Wins |
|---|---:|---:|
| Analytic vs zero prediction | −3.19% | 6/9 |
| MSE-trained vs analytic | +15.03% | 0/9 |
| Rate-proxy model vs MSE-trained | −11.16% | 9/9 |
| Rate-proxy model vs analytic | +2.19% | 0/9 |

With all AMC9 alternatives available, 473,529 bytes total versus earlier AVIF 330,964 (43.08% larger in aggregate, 135.35% larger geometric mean), and no improvement of the previous AMC family minimum. The earlier retained AMC family remains 4.47% smaller by geometric mean and 0.12% smaller by total bytes versus the earlier reference. This is not a new gain.

Fresh speed-0 AVIF at RGB PSNR ≥40 dB, with both chroma subsampling modes and threshold refinement. New sample photo Grace Hopper is an already JPEG-compressed installed Matplotlib 3.10.8 example, resized from 512×600 to 328×384; the other installed sample is 128×128. No original image is distributed.

| Source | AVIF bytes | Best AMC9 bytes | AVIF PSNR | AMC9 PSNR |
|---|---:|---:|---:|---:|
| Grace Hopper (photo) | 36,445 | 49,502 | 40.38 | 40.92 |
| Matplotlib packaging example | 2,540 | 6,801 | 40.32 | 41.25 |
| Generated smooth | 381 | 647 | 43.32 | 53.10 |
| Generated graphic | 510 | 4,453 | 40.57 | 48.36 |
| Generated texture | 15,125 | 21,678 | 40.28 | 40.83 |
| New procedural texture 0 | 4,783 | 6,735 | 40.02 | 40.40 |
| New procedural graphic 1 | 2,514 | 5,849 | 40.22 | 42.72 |
| New procedural texture 2 | 3,538 | 5,155 | 40.26 | 40.61 |

The best AMC9 mode was larger for every fresh sample at 40 dB. The compressed rate model improved over the first neural model on every sample but not over analytic prediction. Quality floors allow unequal PSNR, and examples are not a large independent photo corpus. Per-image model overhead, loss alignment, coarse quantization, and unoptimized Haar plus legacy lowpass coding remain limiting factors. No 30% AVIF-relative claim.

See [aggregate development results](../benchmarks/public_reference/experiment9_development_aggregate_2026-12-15.json), [generated tests](../benchmarks/public_reference/experiment9_public_2026-12-15.json), and [installed sample tests](../benchmarks/public_reference/experiment9_independent_2026-12-15.json). Public data contain test-point columns and selected-stream hashes, not private photos, streams or individual private-image rows.
