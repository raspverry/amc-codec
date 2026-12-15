# AMC12 — causal probability learning, regional competition, and RGB-domain rate allocation

[한국어](AMC12.ko.md)

**Research status:** original experimental codec, not a production format. The goal of 30% smaller complete files than AVIF at equivalent fidelity is **not met**.

## Research direction and mathematical checks

Recent work on [channel-wise wavelet-domain attention and entropy modeling (2026)](https://arxiv.org/abs/2606.00111) and [pruned channel context modeling (DCC 2026)](https://doi.org/10.1109/DCC66757.2026.00014) motivates exploiting cross-channel and cross-scale dependencies without blindly adding model complexity. [Efficient Learned Image Compression without Entropy Coding (2026)](https://arxiv.org/abs/2605.23323) also motivates decorrelating representations rather than relying solely on probability modeling. The latter reports perceptual results using LPIPS, not our RGB PSNR criterion. These papers are motivating references, not experiments reproduced here; their performance numbers are not AMC or AVIF results. AMC12 uses an original integer mixture and band allocation implementation, not a copied architecture.

### 1. Six-expert causal entropy model

The native binary arithmetic coder reads previously decoded spatial residuals, the parent band and the previous channel (the latter is fully decoded). Its six probability specialists are global, spatial, parent, channel, spatial-parent and spatial-channel. For each bit event/group, probabilities and weights are Q12 integers. If Q=4096 and each expert predicts p_i in [1,Q-1], with weights w_i positive and summing to Q, the probability for bit 1 is round(sum(w_i p_i)/Q), clamped to [1,Q-1].

For observed bit b, set L_i = p_i if b=1 else Q-p_i. The integer fixed-share update is:

    u_i = floor(4032 w_i L_i / sum_j(w_j L_j)) + 10
    w'_i = u_i, except w'_0 = u_0 + (4096 - sum_j u_j)

The likelihood denominator is positive; floor rounding makes sum(u_i) at most 4092, so the remainder is nonnegative and all six weights remain positive. The integer sum is exactly 4096. Per-expert probability adaptation uses bounded integer exponential updates with distinct time constants. The regression test checks 1,500 random posterior steps against independent integer arithmetic and verifies the probability/weight invariants. We make no claim that the quantized fixed-share mixture attains an ideal continuous Bayesian regret bound.

The five native modes are direct symbols, median edge prediction, 8×8 zero-tile skip, transmitted per-plane Q8 cross-channel prediction, and cross-channel prediction plus spatial median. All predictors and model updates are causal and reversible. Slope bytes count. The regional mosaic additionally chooses local legacy arithmetic, native mixture, zero tile or per-plane constant coding in independently decoded 64/128 tiles; every mode and length byte counts. No external model is needed. The original packet always remains a candidate; new magic is used only if the complete file is strictly smaller.

The reference recoder supports AMC5 wave variants, AMC10 and AMC11 (including shared profiles with the required model). New magics AW12, AM12 and AL12 distinguish the new entropy packets; older files remain unchanged and can still use their original decoders. Tests compare every reconstructed pixel, not merely PSNR.

### 2. AR12 — rate allocation in the reconstructed RGB domain

Prior experiments often use coefficient-domain quantizer proxies. CDF 9/7 is biorthogonal rather than exactly orthogonal, so isolated subband energy is not generally additive in reconstructed image space. Let e_i denote synthesis of the coefficient quantization error in subband i, retaining other bands at zero. By linearity, E = sum_i e_i. In opponent RGB coordinates the orthonormal color transform preserves the unrounded squared norm:

    ||E||² = sum_i ||e_i||² + 2 sum_(i<j) <e_i,e_j>
    E_new = E - e_i + e'_i

The tests independently check color orthonormality, linear synthesis additivity and the cross-term identity. For each band AR12 evaluates integer base steps 1–255 from a fixed candidate grid, three chroma step ratios (1, 1.5, 2.5), and rounded / broader dead-zone candidates for detail bands. Actual legacy entropy packets and dictionary-coded signed symbols compete. A coefficient-SSE Pareto prefilter controls search cost; then isolated errors are synthesized. A Lagrange multiplier sweep selects feasible initial combinations, and coordinate descent substitutes cheaper band packets while checking RGB rounding/clipping and the quality floor. Float32 caches accelerate the search; the final full-file float64 reference decoder is checked against the requested PSNR floor, and failures are rejected. This is a finite heuristic search, not a proven global RD optimum.

Every selected step/ratio and packet is transmitted; the result is an independent AR12 file. Final exact-symbol entropy competition may further reduce size. Parent-aware recoding uses the already decoded coarser coefficient map, rescaled to the finer integer step units using rational step ratios and deterministic integer rounding. It compares actual complete packet lengths, so transmitting a parent map is unnecessary. The original reconstruction and optional lossless alpha are preserved.

## Measured results

Evaluated on 13 images: six reused deterministic procedural images, three new procedural images (seed 121099, 192×256), and four installed external references (two Matplotlib samples and two scikit-learn samples, thumbnails bounded to 384×384). The external images are reused/available reference samples, **not a held-out natural-photo benchmark**. The previous nine-image private development set was not available in the recreated workspace and was not rerun.

- 1,221 original full-file AMC encode/decode settings across eight baseline modes; RGB PSNR ≥40 dB selection.
- 256 new AVIF libaom speed-0 settings across all 13 images, both 4:4:4 and 4:2:0; the smallest tested qualifying file is selected. AVIF source encoder: Pillow 13.0.0/libavif 1.4.2. Both chroma variants count.
- 270 same-symbol native recoding pairs, selected from the best three eligible originals of each mode per image; **263/270 smaller, geometric mean 7.34% smaller, total bytes 11.67% smaller** than the corresponding original files. Six pairs individually reduce by ≥30%, but these are not comparisons against AVIF.
- 90 regional mosaic second-pass pairs: **0/90** additional full-file wins. The mixed-region synthetic coefficient unit test demonstrates a smaller packet, but the benefit did not generalize to these image bitstreams.
- 13 AR12 adaptive-band files and 13 same-symbol parent recoding pairs: **12/13** improve in the latter pass; total AR12 bytes improve from 144,980 to 143,826 (0.80%).

All recoding pairs compare decoded pixels exactly. A full-file minimum is chosen among measured settings, not an estimate of theoretical entropy. The search at target 40 dB is a common quality floor; actual PSNR and SSIM are published. It is not interpolation at exactly matching quality and is not BD-rate.

| Dataset | Images | Baseline AMC sampled minimum (B) | AMC12 best (B) | AVIF (B) | AMC12/AVIF total | AMC12 wins |
|---|---:|---:|---:|---:|---:|---:|
| New procedural | 3 | 16,140 | 14,897 | 13,274 | 1.1223 | 0/3 |
| Reused procedural | 6 | 29,070 | 27,777 | 26,851 | 1.0345 | 3/6 |
| External references | 4 | 101,766 | 98,313 | 100,519 | 0.9781 | 2/4 |
| Total | 13 | 146,976 | 140,987 | 140,644 | **1.0024** | **5/13** |

AMC12's combined measured minimum improves all 13 baseline minima (6.84% geometric mean, 4.07% total). Compared with AVIF, the 13-image geometric mean ratio is 1.1673: AMC12 is still 16.73% larger on a typical per-image ratio, even though the total bytes differ by only +0.24%. The four-external-image total is 2.19% lower, but its geometric-mean ratio is 1.1756; the package image is a major negative case. These figures must be reported together, not cherry-picked.

| External image | AMC12 B | AVIF B | AMC12 change |
|---|---:|---:|---:|
| China photo | 42,362 | 47,639 | −11.08% |
| Grace Hopper | 36,079 | 36,445 | −1.00% |
| Flower | 14,642 | 13,895 | +5.38% |
| Product-package reference | 5,230 | 2,540 | +105.91% |

Across eight previously published, reproducible reference images (six procedural and two Matplotlib samples), six prior published standalone AMC minima improve. Retaining older modes for the two unaffected images reduces the total from 70,607 to 67,486 bytes (4.42%; geometric mean reduction 4.89%). The retained family ratio to AVIF is 0.7722 geometrically but 1.0251 in total bytes; this includes older specialized flat/graphic modes. It is **not AMC12 alone** and not the previous nine private development images. A procedural smooth image passes the 30% floor in the current comparison, but earlier specialized modes were already smaller. The broad 30% target remains unmet.

## Reproduction and limitations

```sh
make build
make test
python codec/amc12.py encode input.png wave.amc --mode wave_mix --q 16
python codec/amc12.py recode wave.amc wave-smaller.amc
python codec/amc12.py decode wave-smaller.amc decoded.png
python codec/amc12_rd.py encode input.png allocated.ar12 --target 40
python codec/amc12_rd.py recode allocated.ar12 parent.ar12
python codec/amc12_rd.py decode parent.ar12 reconstructed.png
```

Use `benchmarks/experiment12.py --dataset fresh --out out/experiment12/fresh --workers 3 --targets 40` for the initial benchmark. Run the same command with `--dataset public` and `--dataset external` and corresponding output paths; the external set optionally requires matplotlib==3.10.8 and scikit-learn==1.8.0. Then for each dataset run:

```sh
python benchmarks/mosaic12.py out/experiment12/fresh --dataset fresh --out out/experiment12/fresh_mosaic
python benchmarks/rd12.py --dataset fresh --out out/experiment12/fresh_rd --target 40
python benchmarks/parent12.py out/experiment12/fresh_rd --out out/experiment12/fresh_parent
python benchmarks/report12.py
```

Repeat all three dataset-specific commands for public and external before publishing the aggregate. The [summary JSON](../benchmarks/public_reference/experiment12_summary_2026-12-15.json), selected rows and complete baseline/AVIF grids record settings, real bytes, decoded quality and stream hashes. Source photographs and binary files are not redistributed. The first code commit passes [Linux and ARM64 MLX CPU CI](https://github.com/raspverry/amc-codec/actions/runs/49481496997); local final tests passed 31 and skipped the MLX-only test. No M5 Max GPU training occurred in this round.

Search is expensive and can consume substantial memory. Only decode trusted files: no security audit or platform-bit-exact floating point guarantee. Source-image licenses must be checked before any redistribution. There is no large natural-photo training or independent Kodak/CLIC validation here. The next gate is to use licensed, disjoint real-photo data and proper PSNR/SSIM/BD-rate curves, optimize transform and entropy jointly against the measured conditional priors, and avoid any metric-only or generated-content gains that damage protected text/product details.
