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

## AMC7 — conditional integer latent experiment

375 measured encode/decode settings, 275 meeting RGB PSNR ≥40 dB. On the same nine reused development images, AMC7 improved the existing minimum size on 2/9 images. With previous modes retained, the geometric mean size ratio to the earlier AVIF baseline is **0.95532** (4.47% smaller), and total size ratio is **0.99880** (0.12% smaller). All nine selected AMC7 streams were independently re-decoded and checked for exact recorded byte counts, SHA-256, PSNR and SSIM. Quality floor comparisons are not exact perceptual matches.

The identical-reconstruction experiment isolates the new context/predictor packet overhead: 5/27 wins and geometric mean ratio 1.00247 versus v0.5 wave_mix, so the new exact-symbol coder is not broadly better yet. The two family-minimum improvements came from adaptive quantization variants; the attribution to specific predictor or entropy mechanisms is not established. No neural-network training or 30% result. Aggregate data only, per-image private inputs excluded.

## AMC8 — spatial competition

See [AMC8](AMC8.md) for derivation, format, ablations and benchmark commands. On nine reused images at RGB PSNR ≥40 dB, midpoint spatial competition reduces AMC8's own root-only geometric-mean size by 7.40% (7/9 wins), but no previous AMC family minimum is improved. AMC8 alone is 35.27% larger than the reused earlier mixed-speed AVIF reference by geometric mean. A separate fresh AVIF speed-0 evaluation on three deterministic synthetic images is published with full settings. The retained family minimum is unchanged. The next experiment should address the constrained candidate set, per-tile header cost, and learned analysis/synthesis rather than treating more partition choices as proof of a 30% saving.

## AMC9 — learned synthesis and rate-proxy ablation

[AMC9](AMC9.md) uses reversible Haar lifting, a true two-layer ReLU model trained on generated sources only, and explicit quantized highpass correction. The model is charged per file. A rate-proxy objective plus sparse/coarser Q10 weights reduces the embedded model from 1,188 to 199 bytes, and improves geometric mean complete file size by 11.16% versus the first model across nine development images at 40 dB. It is still 2.19% larger than analytic prediction. No previous family minimum improves; fresh speed-0 AVIF is smaller on all eight new test fixtures. This is evidence that predictor MSE alone is insufficient and that further training must optimize quantized reconstruction and rate jointly. The 30% target remains unachieved.

## AMC10 — joint transform, companding, and entropy learning

[AMC10](AMC10.md) trains a compact 12-dimensional orthogonal transform, per-lane nonlinear companding and quantizer steps, and integrated Laplace prior in one noise-relaxed coefficient-domain objective. An interleaved integer rANS backend and same-reconstruction entropy recode were implemented. Recode reduced size in 38/53 selected files (3.18% geometric mean). Learned rotation did not improve validation relative to the frozen identity transform, and fixed learned CDFs were not selected over adaptive coding on the forced learned development streams at 40 dB. Adaptive band-step refinement improves one previous AMC minimum by 2.11%, moving the retained family to 4.69% geometric-mean saving (0.30% total saving) vs the reused earlier AVIF reference. AMC10 alone is larger by geometric mean, and all three newly generated tests remain larger than fresh AVIF speed 0. The 30% target remains unachieved; subsequent major progress requires much stronger natural-image training data, full reconstruction-aware learning, and a sufficiently capable analysis/synthesis transform.

## AMC13 — learned conditional reconstruction on source-disjoint sources

[AMC13](AMC13.md) trains AF13 on 2.7 million sampled pixels and AD13 on
7.14 million nonzero wavelet coefficient samples using six source images,
two validation sources, and three source-disjoint test images. AF13 worsens
validation relative MSE; AD13 improves it by 0.53%. AD13 increases PSNR
on 166/168 same-base-stream pairs, but neither learned method improves a
40 dB minimum when full wrapper/model costs count. The expanded retained
AMC12+13 family across seven actual images totals 177,759 vs AVIF 166,336
bytes at the 40 dB floor. Source-disjoint three-image total is 20.71%
larger; no 30% achievement. Training model and rate logs, Gaussian
test-channel and reverse-water-filling verification, measured file hashes,
negative results and partial-grid recovery limitation are published.

## AMC14 — vector coding and anisotropic allocation

[AMC14](AMC14.md) uses 32 BSDS500 train and 8 validation sources, learned
entropy-constrained Q4 vector dictionaries and an independent four-image
Kodak test (384px), plus four reused controls. The validation proxy improves
0.51%, but complete vector files do not beat prior family minima; AP14
wins 0/96 exact packets. AQ14 beats AR12-parent on 3/8 and improves one
wider family minimum by 0.68%. Four fresh retained files total 142,348 vs
133,235 AVIF bytes at the 40 dB floor; no 30% wins. Data manifests, measured
file hashes, full grids and monotone training traces are published.
