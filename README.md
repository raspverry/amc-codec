# AMC Codec — Adaptive Multiscale Image Compression

[한국어 설명 (Korean)](README.ko.md) · [Research log](docs/RESEARCH.md) · [한국어 연구 기록](docs/RESEARCH.ko.md)

AMC is an experimental, independent still-image codec research project. Its goal is to reduce complete file size by **at least 30% versus AVIF at equivalent quality** while preserving original image content. This is a research target, not an achieved result.

## Status

| Stage | Result |
|---|---|
| v0.5 | Adaptive wavelet, hierarchical entropy, palette and surface modes. Best exploratory geometric-mean file-size ratio: 0.9613 vs AVIF at RGB PSNR ≥ 40 dB, over nine development images; aggregate bytes ratio 1.0067. |
| v0.6 | 745 additional actual encode/decode configurations across eight transform variants. No improvement over the v0.5 minimum on those nine images. Kept as an experimental branch of the codec. |
| v0.7 experimental | [Nonlinear integer latent predictor and conditional rANS](docs/AMC7.md); early experiment, no 30% claim. |
| v0.8 experimental | [Spatial rate–distortion competition](docs/AMC8.md), 7.40% smaller than its own root-only baseline at 40 dB, but 0/9 previous family minima improved. No new AVIF gain. |
| v0.9 experimental | [Learned nonlinear predictive lifting](docs/AMC9.md), trained rate-proxy model reduces full files by 11.16% versus the first learned model, but is still larger than analytic and AVIF baselines. No new family minimum. |
| v0.10 experimental | [Joint learned transform and entropy model](docs/AMC10.md), one previous minimum improved by 2.11%; retained family 4.69% smaller by geometric mean vs reused AVIF. Target not met. |
| v0.11 experimental | [End-to-end multiscale neural lifting](docs/AMC11.md); fresh synthetic shared files 29.07% smaller geometrically than the fixed ablation, still larger than AVIF. No new family minimum. |
| v0.12 experimental | [Causal context mixture and pixel-domain RD allocation](docs/AMC12.md); 6 of 8 previously published reference minima improve. Across 13 newly evaluated images, total bytes are 0.24% above AVIF and geometric mean 16.73% above. Target not met. |
| v0.13 experimental | [Source-disjoint learned reconstruction](docs/AMC13.md); AD13 improves PSNR on 166/168 same-symbol pairs, but no 40 dB minimum improves. Extended family total on three source-disjoint tests is 20.71% larger than AVIF. Target not met. |
| v0.14 experimental | [Source-disjoint vector coding and anisotropic allocation](docs/AMC14.md); one historical family minimum improved by 0.68%; four fresh images total 6.84% larger than AVIF. Target not met. |
| Next | Larger source-disjoint natural-photo training, joint quantized analysis/synthesis and spatial/channel entropy, deterministic decoding and independent evaluation. |

The development images were reused; these numbers are not independently validated benchmark claims. Private or commercial source images are not included in this public repository. A reproducible synthetic benchmark is provided, and independent images can be supplied locally.

## Quick start

Requires Python 3.12+, a C compiler, and the dependencies in `requirements.txt`.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make build
make test
python codec/amc5.py encode input.png output.amc --mode wave_mix --q 12
python codec/amc5.py decode output.amc decoded.png
python codec/amc6.py encode input.png experimental.amc --mode tree32 --q 10
python codec/amc6.py decode experimental.amc decoded.png
python codec/amc7.py encode input.png conditional.amc --mode wave_context --q 10
python codec/amc7.py decode conditional.amc decoded.png
python codec/amc8.py encode input.png spatial.amc --psnr 40 --depth 2
python codec/amc8.py decode spatial.amc decoded.png
python codec/amc9.py encode input.png learned.amc --mode learned --model benchmarks/public_reference/amc9_model_q10_2026-12-15.json
python codec/amc9.py decode learned.amc decoded.png
python codec/amc10.py encode input.png joint.amc --mode hybrid --calibrate --adapt-steps --model benchmarks/public_reference/amc10_identity_model_2026-12-15.json
python codec/amc10.py decode joint.amc decoded.png
python codec/amc11.py encode input.png neural.amc --q 6 --model benchmarks/public_reference/amc11_learned_model_2026-12-15.json
python codec/amc11.py decode neural.amc decoded.png
python codec/amc12_rd.py encode input.png allocated.ar12 --target 40
python codec/amc12_rd.py recode allocated.ar12 parent.ar12
python codec/amc12_rd.py decode parent.ar12 decoded.png
python codec/amc13_auto.py encode input.png restored.amc --target 40
python codec/amc13_auto.py decode restored.amc decoded.png
python codec/amc14_auto.py encode input.png result.amc --target 40
python codec/amc14_auto.py decode result.amc reconstructed.png
make benchmark
```

Inputs and reconstructed outputs remain local; generated binary files are ignored. For private test images, use `python benchmarks/run.py --input-dir private_data --out out/private --speed 0`. The benchmark evaluates actual full file lengths and decoded RGB image quality. Default synthetic images are generated deterministically without external assets. Linux reference tests and prior v0.12 Apple Silicon MLX CPU CI verified; M5 Max GPU performance and full cross-platform pixel identity have not been verified.

## Research ground rules

- Report full encoded bytes including all per-image side information and transmitted weights.
- Use matched achievable quality, AVIF libaom speed 0 and both full and subsampled chroma for final testing; separate PSNR-based fidelity from perceptual studies.
- Publish unsuccessful experiments, reproducible parameters and limitations.
- Never silently generate text, product identity or other protected details in the fidelity profile.
- Experimental reference code; only decode trusted input. No production security audit or cross-device numerical guarantee yet.

## License

Public research repository. A distribution/reuse license has not yet been selected; no additional license grant is implied. Third-party dependencies retain their own licenses.
