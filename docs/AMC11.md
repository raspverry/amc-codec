# AMC11 — end-to-end multiscale neural lifting

[한국어](AMC11.ko.md)

## Motivation and scope

The 2026 paper [Multiple Scale Latents for Learned Image Compression](https://arxiv.org/abs/2608.10952) motivates exploiting dependencies across scales. Its reported results are not AMC results or an AVIF comparison. AMC11 is an original compact experiment, not a reproduction of that architecture. Unlike AMC10's coefficient-domain objective, AMC11 jointly optimizes analysis, synthesis, quantizers and conditional probability parameters using reconstructed RGB pixels. The 30% AVIF reduction remains an unmet goal.

For each scale, a Haar split yields low-pass RGB L and nine detail channels D. Two bounded two-layer tanh networks U and P perform a lifting pair:

    L' = L + U(D)
    D' = D - P(F(L'))

F contains the center RGB and four neighbor differences. The exact real-arithmetic inverse is D = D' + P(F(L')), L = L' - U(D), followed by inverse Haar. Three scales recurse on L'. Training minimizes normalized pixel MSE plus 1.5(q/4)^2/128^2 times summed integrated-Laplace symbol NLL in bits/pixel. Steps are exp(logstep) q/128; hard rounding is used in the forward pass and straight-through gradients in training. The differentiable noise-mode objective has its full-network gradients checked against centered finite differences. No claim of a true gradient through hard rounding is made.

The coarsest latent uses a factorized probability model. Each finer band uses eight decoder-known activity bins from integer coarser symbols, with learned log-scale prior plus learned channelwise gain times log1p(activity representative). The context is detached during learning; the integer schedule is identical at encode and decode. An indexed rANS implementation supports the associated CDF schedule. Actual band packets compete by total bytes against adaptive context coding, Zstandard, and interleaved fixed Laplace rANS. Model and per-band probability overhead are counted. No external neural network weights are required by a standalone file.

## Reproducible training

A fixed zero-network ablation learns only quantizer steps and priors (including context gain). The learned model also trains U and P. Both use 96 generated train images (seed 110061), 16 disjoint generated validation images (seed 110077), 1,600 steps, 8 patches of 48×48, width 32, 3 levels, Adam, learning rate 0.002, random q in 3,5,8,12,18. Neither uses the development photos. They are CPU smoke models, not models trained on a diverse natural-photo corpus.

| Model | Q12 compressed model | Validation mean RD loss before | After |
|---|---:|---:|---:|
| Fixed | 207 B | 0.00385329 | 0.00208129 |
| Learned | 6,279 B | 0.00387175 | 0.00161113 |

The learned validation proxy is 22.6% below the final fixed model; it is not a file-size claim. Frozen packets and complete training traces are in `benchmarks/public_reference/amc11_*_model_2026-12-15.json`.

Standalone AM11 files contain an actual Q12 model packet, quantized latent bands and optional lossless alpha; the header checks shape, lengths and CRC. Shared-profile files replace the model with a 32-byte SHA-256 identifier and require the exact external packet. They are not standalone. One-time model distribution is also reported in aggregate, and no shared model is assumed free. Float reference inference is not guaranteed bit-exact across platforms.

## Actual rate/distortion

On 20 images, 514 distinct AMC11 encode/decode configurations were evaluated; 120 selected standalone/shared pairs (240 complete files) were decoded again and verified pixel-identical between the two profile modes. 102 fresh AVIF libaom speed-0 settings were tested on three new procedural images (seed 111099), both 4:4:4 and 4:2:0. The other AVIF results reuse earlier experiments. For each mode and image, select the smallest measured file at RGB PSNR >= 40 dB; this is a quality floor, not exact PSNR matching and not a BD-rate figure. SSIM, PSNR, hashes and both encoded sizes are recorded in public rows. Development records remain aggregate-only.

| Dataset | n | AVIF total B | Fixed standalone B | Learned standalone B | Learned shared B | Learned shared + model once B |
|---|---:|---:|---:|---:|---:|---:|
| Reused development (6 speed-0, 3 speed-2 AVIF) | 9 | 330,964 | 803,493 | 1,014,177 | 957,954 | 964,233 |
| Reused procedural (speed-0 AVIF) | 6 | 26,851 | 93,438 | 111,046 | 73,564 | 79,843 |
| Fresh procedural (speed-0 AVIF) | 3 | 11,165 | 51,114 | 56,062 | 37,321 | 43,600 |
| Reused external reference (speed-0 AVIF) | 2 | 38,985 | 98,902 | 115,781 | 103,287 | 109,566 |

Fresh procedural learned shared file geometric mean ratio to the fixed shared ablation = 0.70931 (29.07% reduction); total ratio = 0.73773 (26.23% reduction). Both are comparisons to **our fixed neural-lifting ablation**, not AVIF. With one-time learned model added, fresh total is still 3.905× AVIF. The learned standalone version wins 0/20 against AVIF; shared wins 1/20. No development-family minimum improves. Retained family ratio to the earlier mixed-speed AVIF on nine reused development images is unchanged at 0.95306 geometrically and 0.99697 by total bytes.

Important negative result: across 2,056 band packets, selected tags are adaptive 1,781, Zstandard 246, fixed rANS 29, conditional indexed rANS 0. Conditional coding is correct but the simple learned discrete-Laplace prior did not beat existing entropy alternatives after header costs. Larger networks alone are not a solution. Poor correspondence between synthetic training and photos, low-capacity conditional model and lack of hierarchical spatial entropy coding are plausible explanations, not demonstrated causal findings.

## Run

```sh
make build
make test
python codec/amc11.py encode input.png output.amc --q 6 --model benchmarks/public_reference/amc11_learned_model_2026-12-15.json
python codec/amc11.py decode output.amc decoded.png
python benchmarks/experiment11.py --dataset fresh --avif --workers 3 --out out/experiment11/reproduction --fixed benchmarks/public_reference/amc11_fixed_model_2026-12-15.json --learned benchmarks/public_reference/amc11_learned_model_2026-12-15.json
```

### Apple Silicon training

The [MLX](https://ml-explore.github.io/mlx/build/html/index.html) backend shares the CPU graph. Local Linux verification passes 25 tests and skips the MLX-specific test. The [GitHub workflow](https://github.com/raspverry/amc-codec/actions/runs/49466454048) passed the Linux reference test and the Apple Silicon ARM64 MLX CPU full-test and five-step training steps. This validates a separate MLX CPU execution, not a Metal GPU run. No M5 Max GPU speed or successful GPU run has been measured here.

```sh
pip install -r requirements-mlx.txt
# Start with a hardware smoke test, then increase size.
python benchmarks/train11.py --backend mlx --mlx-device gpu --steps 20 --batch 2 --width 4 --patch 16 --out out/mlx-smoke
python benchmarks/train11.py --backend mlx --mlx-device gpu --train-dir data/train --val-dir data/val --width 64 --steps 20000 --batch 16 --patch 128 --out out/mlx-large
```

Use disjoint properly licensed training/validation sources, plus a third untouched test set. The loader rejects exact-file duplicates, not near-duplicates; curate separately. Local images, checkpoints and split hashes remain outside the public repository by design. Resume checkpoints store only weights, not Adam state. The next research gate is a representative natural-image split and learned spatial/channel entropy that demonstrably beats adaptive coding on identical symbols; only then compare strict full-file RD curves to speed-0 AVIF and evaluate perceptual fidelity. Do not replace the existing best codec with AMC11.
