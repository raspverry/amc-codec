# AMC10 — joint learned transform, companding and entropy model

[한국어](AMC10.ko.md)

## Research motivation

The 2026 [rate–distortion theory for learned image compression](https://arxiv.org/abs/2601.09254), [deployment-oriented learned image coding review](https://arxiv.org/abs/2610.22421), and [joint activation and weight quantization study](https://arxiv.org/abs/2611.13707) motivate testing the coupling between latent transform, quantizer and probability model. Their results are not evidence that AMC compresses better than AVIF. AMC10 is an original small transform-learning experiment, not a reproduction of these networks or a deep production autoencoder.

## Model and training

An existing 9/7 wavelet pyramid and fixed opponent-color transform produce detail subbands. Edge-pad each band's odd dimensions and gather 2×2×3 coefficient vectors; divide by the band's global quantizer s. For a vector x, train orthogonal W, companding scale c, quantization width d, and zero-mean Laplace scale b:

```
z = x W
v = c asinh(z/c)
u = v/d
k = round(u)
z_hat = c sinh(k d/c)
x_hat = z_hat W^(-1)
```

All nonlinear and step coefficients are per latent lane. The training relaxation uses uniform noise eta in [-0.5,0.5] instead of rounding, and minimizes normalized coefficient MSE plus lambda times an integrated Laplace bit cost with lambda=0.10. Integrated mass is F(u+eta+0.5)-F(u+eta-0.5). The decoder uses deterministic quantized model parameters, actual discrete symbols and a real entropy stream. Training uses analytic NumPy gradients and an SVD polar projection onto orthogonal matrices after each Adam update. Coefficient-domain MSE equals reconstructed-vector MSE for exactly orthogonal W during training; the full wavelet and boundary operation are not assumed orthogonal in image space.

Writing C=cosh((v+d eta)/c), e=c sinh((v+d eta)/c)-z, and a=z/c, the companding derivatives include dv/dz=1/sqrt(1+a²), dv/dlog(c)=v-z dv/dz, and d(z_hat)/dlog(d)=C d eta. The training gradient also differentiates the integrated Laplace mass with respect to latent value and log scale. Tests compare those derivatives, including rotation and both quantization parameters, against independent centered finite differences.

Two models train on the same 32 procedural images (98,400 vectors) and eight disjoint validation images (24,600 vectors); one freezes W=identity to isolate rotation learning. Q14 matrix, Q8 log-companding/step parameters and Q15 geometric probability ratios are packed and compressed as a complete model per learned file. The frozen identity model is 95 bytes and rotated model 362 bytes. No privately sourced photo is used for training.

## Actual coding and rate allocation

The quantizer compares rounded, floor, ceiling and zero symbols by latent reconstruction error plus a fixed-CDF rate cost; escape cost is a proxy. A new integer interleaved rANS backend uses 12 per-lane CDFs and a single state. Each CDF is derived from a Q15 ratio using integer recurrence and 12-bit largest-remainder normalization, including escapes. It needs no transmitted per-lane empirical histogram. Exact-symbol alternatives compete by actual lengths: interleaved learned-prior rANS, adaptive AMC5 symbol packets and an optional calibrated prior. A one-byte scale index chooses deterministic powers of two in Laplace scale. When W is exactly identity, the same quantized symbols can be restored to a 3-plane spatial map to preserve spatial context; cropped padding symbols are irrelevant to retained samples.

The hybrid mode competes scalar bands and learned bands using normalized coefficient squared error plus weighted actual bytes. Optional adaptive band steps transmit a two-byte marker and index for alternative scalar/learned step multipliers (1, 1.5, 2, 0.75, 1.25). This is local approximate rate–distortion competition rather than a proof of optimal RGB PSNR. Full-image decode metrics decide the benchmark minimum at each quality floor. The `recode` operation preserves reconstructed pixels and never increases file length, testing calibrated rANS and spatial identity packets on selected existing learned bands. The scaled-band wrapper is preserved unchanged during recode.

## File structure and reproducibility

32-byte little-endian outer header (magic AM10, dimensions, channels, q, mode, flags, model/tree/alpha lengths, CRC32), compressed transmitted model if needed, length-framed subband packets, optional lossless alpha. The reference decoder uses floating-point wavelet, orthogonal inverse and nonlinear synthesis; full cross-platform bit-exactness and untrusted-file hardening remain unverified. Interleaved rANS C and Python implementations are verified to have identical streams for the test fixture.

```sh
make test
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/train10.py
python codec/amc10.py encode input.png output.amc --q 8 --mode hybrid --calibrate --adapt-steps --model benchmarks/public_reference/amc10_identity_model_2026-12-15.json
python codec/amc10.py decode output.amc decoded.png
python codec/amc10.py recode output.amc recoded.amc
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/experiment10.py --dataset fresh --avif --speed 0 --identity benchmarks/public_reference/amc10_identity_model_2026-12-15.json --learned benchmarks/public_reference/amc10_learned_model_2026-12-15.json --out out/amc10_fresh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/recode10.py out/amc10_fresh --out out/amc10_recode
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python benchmarks/refine10.py out/amc10_fresh --fresh --model benchmarks/public_reference/amc10_identity_model_2026-12-15.json --out out/amc10_refine
```

Weights are frozen as Base64 of the actual compressed packet with SHA-256 plus training/validation measurements; retraining may differ across numerical environments. Source images and generated codestreams remain local.
