# AMC14 — source-disjoint vector coding and anisotropic allocation

[한국어](AMC14.ko.md) · [Measured results](../benchmarks/public_reference/experiment14_summary_2026-12-15.json)

**Result: the 30% AVIF reduction target is not achieved.** One existing family minimum is improved (167 bytes on Kodak 19); publishing the negative results is essential to choosing the next architecture.

## Research basis and mathematical verification

- Zhang et al., *Bridging distortion and perception: Variable-rate image compression with multi-level codebook learning*, JVCIR (2026), [DOI](https://doi.org/10.1016/j.jvcir.2026.104855). Abstract and public introduction motivate rate-dependent codebooks; full article not assessed.
- Cao et al., *EF-LIC*, ICML 2026 [PMLR 306](https://proceedings.mlr.press/v306/cao26e.html): motivates vector quantization/context-based hierarchical representations. Their learned architecture and perceptual-metric results are not reproduced here. AMC14 retains original content and uses RGB PSNR; literature metrics and this experiment are not interchangeable.

AV14 operates on the existing four-level color/wavelet transform. The 2×2 blocks of normalized high-frequency coefficients use six groups (luma/chroma × three orientations), a 64-entry codebook including zero, plus a scalar escape. For vector \(v_i\), choose the codeword or escape minimizing squared error plus a rate proxy. For a group, the smoothed training objective is

\[
J=\sum_i (\|v_i-c_{j_i}\|^2+\lambda[-\log_2 p_{j_i}+r_{\mathrm{escape},i}])-\lambda\alpha\sum_j\log_2p_j.
\]

For fixed assignments, the optimal unconstrained centroid is the conditional sample mean; rounding coordinatewise to the Q4 lattice minimizes its constrained squared error. The escape is kept fixed. Minimizing over the probability simplex by a multiplier gives \(p_j=(n_j+\alpha)/(N+65\alpha)\), with \(\alpha=8\). Minimizing assignments, centroids, and probabilities in alternation is nonincreasing on this training objective; this is **not** a proof of monotonic actual file size, especially after discrete Q12 probability quantization or model framing. All 18 group/lambda training traces were numerically checked for nonincrease. Validation used a common score \(D+0.22R\); learned centroids improve this score by 0.5108% in aggregate (equally sampled groups), with all six groups improving vs a fixed analytic dictionary with separately fitted priors.

Three complementary coding experiments:
- AV14: all-vector bands and mixed scalar/vector channel masks. Exact scalar escape; fixed-model SHA-256 or embedded Zstandard-compressed model. A 62-byte header plus 2,826 bytes for the learned embedded model; raw model 4,248 bytes. Fixed model external download is not counted in a fixed-model file, so compare embedded separately.
- AP14: exact joint ternary support/sign alphabet (3^4 = 81) for each 2×2 group, conditional entropy and separate magnitudes. Recoding leaves every reconstructed pixel unchanged. No model.
- AQ14: quarter-unit independently selected color steps, bitstream carries three positive Q2 steps when the compact AR12 pair is not representable. For integer parent symbol k and quarter-unit steps a,b, rescaling uses sign(ka) floor((|ka|+floor(b/2))/b). This matches nearest integer with ties away from zero and the prior rational AR12 cases in unit tests. Candidate bands compete by actual packet bytes and RGB synthesis error, then parent contexts are re-encoded and decoded quality checked.
- AMC14 auto: selects the smallest quality-qualified actual complete file in the AR12/AV14/AP14/AQ14 branch (not a search of every historical codec). Default embedded model; AR12 is retained as fallback.

## Dataset and protocol

Separate BSDS500 train/validation sources (32 and 8 images, native resolution), deterministic sorted-file selection, 390,000 and 97,500 sampled vectors, respectively. Six groups × six normalization steps (3, 6, 10, 17, 28, 48). Frozen weights evaluated on four previously unused Kodak images 01, 07, 13, 19, reduced to 384-pixel longest side by Pillow LANCZOS; **not the full native-resolution Kodak benchmark**. Four exact-hash v0.12 controls are separately reported; not fresh AVIF encodes. Source paths, Git blob hashes, RGB SHA-256 and sizes are recorded. BSDS500 is for noncommercial research/education per [Berkeley](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/). Dataset citation: Martin et al., ICCV 2001; Arbelaez et al., TPAMI 2011. Sources are not redistributed; the learned weights are research-only, no commercial-use permission is established. Kodak sources are test-only; no original photos or encoded images included.

Actual file length, including header/embedded model; RGB PSNR ≥40 dB floor and decoded SSIM. AVIF speed 0, both 4:4:4 and 4:2:0; tested quality values and local boundary refinement (not an exhaustive grid). All four fresh AVIF winners 4:4:4. Historical AMC control is a limited strong grid of AR12-parent, scalar, wave_mix, wave_adapt, wave_mix_420 and exact context recoding; retained minima are an offline portfolio of evaluated formats, not output of the new CLI alone.

| Kodak | AVIF bytes | AMC12 best | AQ14 trial | Retained best | Retained PSNR dB |
|---|---:|---:|---:|---:|---:|
| 01 | 36,141 | 39,842 | 39,906 | 39,842 | 40.0018 |
| 07 | 21,043 | 26,721 | 27,005 | 26,721 | 40.1060 |
| 13 | 52,712 | 51,332 | 52,233 | 51,332 | 40.0116 |
| 19 | 23,339 | 24,620 | 24,453 | 24,453 | 40.0034 |
| Total | 133,235 | 142,515 | 143,597 | 142,348 | — |

- Four fresh: retained +6.84% total bytes and +9.32% geometric mean vs AVIF, one win, zero 30% wins. 19 improves previous AMC minimum 0.68%.
- Four reused: retained 98,313 vs 100,519 bytes (−2.19% total, +17.56% geometric mean).
- Eight combined: retained 240,661 vs 233,754 (+2.95% total, +13.37% geometric mean), 3/8 wins, zero 30% wins. Embedded and fixed portfolios identical.
- AV14 all-vector: zero vector bands selected. Mixed: 15 bands selected across five images, but zero improvements over AMC12 family. Learned model helps proxy, not full file. AP14: 0/96 exact packet wins. AQ14: 3/8 smaller than AR12-parent, aggregate −0.61% on those eight raw trials; only 1/8 beats wider historical family. These are not equal-PSNR interpolated BD-rate results; small quality differences and restricted sample remain.

## Reproduce

Use requirements.txt, make build/test; local source files following the pinned [manifest](../benchmarks/public_reference/amc14_data_2026-12-15.json) in train/validation/test directories. The following commands use an experiment directory E and data directory D. Set OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1 for CPU runs.

```sh
D=local_data/amc14
E=out/experiment14
python benchmarks/train14.py --data "$D" --out "$E/train"
python benchmarks/train14_fixed.py --data "$D" --out "$E/fixed"
python benchmarks/baseline14.py --data "$D" --out "$E/baseline" --kind avif
python benchmarks/baseline14.py --data "$D" --out "$E/baseline" --kind amc
# Optional v0.12 controls (omit --external-base for fresh Kodak only):
python -m pip install matplotlib==3.10.8 scikit-learn==1.8.0
B=out/experiment12/external_rd
python benchmarks/rd12.py --dataset external --out "$B" --target 40
python benchmarks/experiment14.py --data "$D" --baseline "$E/baseline" --external-base "$B" --model "$E/train/amc14_model.json" --analytic-model "$E/fixed/amc14_fixed_model.json" --all-vector-only --names 01 07 13 grace_hopper Minduka_Present_Blue_Pack china flower --out "$E/eval"
python benchmarks/experiment14.py --data "$D" --baseline "$E/baseline" --model "$E/train/amc14_model.json" --analytic-model "$E/fixed/amc14_fixed_model.json" --all-vector-only --names 19 --out "$E/eval19"
python benchmarks/experiment14.py --data "$D" --baseline "$E/baseline" --external-base "$B" --model "$E/train/amc14_model.json" --analytic-model "$E/fixed/amc14_fixed_model.json" --out "$E/mixed"
python benchmarks/pattern14.py --data "$D" --baseline "$E/baseline" --external-base "$B" --out "$E/pattern"
python benchmarks/alloc14.py --data "$D" --baseline "$E/baseline" --external-base "$B" --out "$E/alloc"
python benchmarks/report14.py --experiment "$E" --out "$E/report"
python codec/amc14_auto.py encode input.png result.amc --target 40
python codec/amc14_auto.py decode result.amc reconstructed.png
```

Benchmark runtime: Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0, zstandard 0.25.0; optional controls used matplotlib 3.10.8 and scikit-learn 1.8.0. Local Linux suite: 42 passed, 1 MLX-only skipped (43 total). Unit tests include odd dimensions, exact vector and mixed packet decode, alpha, CRC/model digest rejection, parent-ratio equivalence and complete-file quality floor. GPU training and new Apple Silicon cross-platform results have not been validated here. No production decoder/security or browser integration claim.

## Next research gate

A bigger *joint* transform/context model trained against reconstructed pixels and real bitstream costs, rather than adding more local codebook/entropy variants to a fixed wavelet, is the next credible route. Use a larger permitted dataset, independent native resolution Kodak/CLIC or other locked tests, multiple RD points and BD-rate, measured encoder/decoder throughput and model distribution overhead. The 30% target must be independently verified, not inferred from training proxy improvement.
