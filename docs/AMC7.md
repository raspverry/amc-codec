# AMC7 experimental conditional latent coder

[한국어 (Korean)](AMC7.ko.md)

This version tests a discrete learned nonlinear latent residual transform on CDF 9/7 detail bands, not an end-to-end neural autoencoder. Each band uses previous decoded parent coefficients, already decoded orientations and an integer coarse proxy. An orientation-gated nonlinear feature bank with 13 dimensions is fitted per image using regularized least squares. The Q8 weights are transmitted only if the complete predicted-residual packet costs fewer bytes than the old symbol coder.

The decoder calculates integer prediction `p = floor((F w + 128)/256)` and restores `k = r + p` exactly. Another candidate splits residual or original symbols into eight deterministic context bins and uses an independent categorical rANS table for each bin. The context map is regenerated solely from previously decoded values. Table bytes, packet lengths, predictor weights and mode tags are included. Ordinary `wave_context` preserves the exact v0.5 `wave_mix` reconstruction at equal q in 4:4:4 mode. An adaptive variant derives the local quantizer width from previously decoded context; it changes the rate-distortion trade-off and must be compared by actual quality, not equal q.

No cross-platform floating-point determinism guarantee is claimed for the inherited wavelet transform or RGB transforms. All integer latent prediction is deterministic by construction on bounded valid symbols; malformed streams have not received a production security audit. Do not decode untrusted inputs. No PyTorch/MLX neural training or generative model is included.

```sh
python codec/amc7.py encode input.png output.amc --mode wave_context_adapt --q 10
python codec/amc7.py decode output.amc decoded.png
python benchmarks/experiment7.py private_data --out out/experimental --quick
```

The experimental script compares actual encoded files at a PSNR floor and includes an identical-reconstruction AMC5/7 ablation; no private dataset is shipped. It expects PNG files in the input directory. Its quick mode is exploratory and not the final coverage of quality points.
