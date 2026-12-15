# Research log / 연구 기록

[Korean version](RESEARCH.ko.md)

## 2026-12-15 — Initial public checkpoint

- AMC v0.5: adaptive multiscale and palette coding, nine reused development images at PSNR ≥40 dB: 5/9 smaller than AVIF, geometric mean size ratio 0.961326, aggregate byte ratio 1.006668. Preliminary, not independent or perceptually matched.
- AMC v0.6: four to sixty-four pixel quadtree orthogonal transforms, pyramid residuals, image-specific separable KLT. 745 actual configurations; no image improved the v0.5 minimum. The family minimum remains unchanged. Keep failures visible rather than treating broader mode count as success.
- The Parseval, quantized basis, reverse-water-filling and lossless symbol roundtrips were numerically checked. Gaussian covariance-based estimates are theoretical diagnostics, not actual bitstream rates or universal bounds.
- No public natural-photo holdout, trained neural codec or Apple Silicon benchmark yet. Previous private images and raw data are excluded from this repository.

## Next experiments

1. Actual integer conditional coding and deterministic nonlinear predictors, with explicit per-image parameter bytes and ablations against identical symbols.
2. Learned analysis/synthesis transform with a bounded decoder, separate fidelity and perceptual objectives, and ROI correction for protected text/colors.
3. Frozen licensed datasets and full AVIF baseline, several matched quality points, geometric mean and total bytes, with independent holdout and confidence intervals.
4. Reproducible CPU and then Apple Silicon builds; measured speed, memory, compatibility and model footprint.

## Literature

- Tatwawadi et al. (2026), [What Matters in Practical Learned Image Compression](https://arxiv.org/abs/2605.05148). Perceptual comparative results are not equivalent to PSNR-matched compression; no PICO model or code is copied into AMC.
- He et al. (2026), [Enhancing learned image compression through side information autoregression](https://doi.org/10.1016/j.jvcir.2026.104863). Motivation for charging the cost of side information and measuring conditional entropy improvements; no reproduction claim.
- [A Theoretical Framework for Rate-Distortion Limits in Learned Image Compression](https://arxiv.org/abs/2601.09254) (2026). Motivation for using the Gaussian model as a diagnostic and distinguishing it from measured bitstreams.

## Public synthetic benchmark — quick grid

Three deterministic generated images, PSNR ≥40 dB, AVIF speed 4, measured complete files (bytes):

| Image | AVIF | AMC5 | AMC6 |
|---|---:|---:|---:|
| Smooth | 614 | 68 | 270 |
| Graphic | 581 | 186 | 2,376 |
| Texture | 22,262 | 17,581 | 16,323 |

See `benchmarks/public_reference/synthetic_quick_2026-12-15.json` for exact quality and settings. This small synthetic test is a functional reproducibility example, not the independent natural-image target. AVIF speed 0 and finer settings could change rates.
