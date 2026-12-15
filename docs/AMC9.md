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
