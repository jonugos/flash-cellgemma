# Master Statistical Benchmark Tables, Paper 2 (`FlashCellGemma`)

- **Hardware:** `NVIDIA GeForce RTX 5060 Laptop GPU` (Base VRAM: `3.26 GiB`, Peak VRAM: `7.39 GiB`)

- **Evaluation Splits:** `200` curated experimental conditions (`72` calibration + `128` paired test: `84` verified unseen zero-shot active + `12` `SciPlex 3` in-corpus assay reference active + `32` cell-line/dose-matched 0-DEG inert; all `128` test conditions paired across `M = 10` distinct-control-cell AR rollouts at `max_new_tokens = 1024` = `1280` rollouts).

- **Split Disjointness & Negative-Control Audit:** `smiles_sft_train_leak=0`, `tahoe_sciplex_overlap=0`, `hgnc_sft_train_leak=0`, `smiles_cal_test_intersection=0`, `hgnc_cal_test_intersection=0`, `norman_gene_cal_test_intersection=0`, `max_inert_n_sig_fdr05=0`, `max_inert_wilcoxon=1.2328`.

## Table 1A (Primary Headline). Verified Unseen Zero-Shot Perturbations (n = 84, excl. SciPlex 3)

| Method | Seq. Latency (s) | 10-Cell Batched (s) | Shared-KV Latency (s) | Speedup vs AR M=10 (Shared-KV / 10-Cell / Seq) | Total FLOPs / Cond. | ROC-AUC [95% CI] | PR-AUC [95% CI] | Pearson Δ [95% CI] | DEG R² (k=20) | Overlap@100 | Dir. Match |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| CellGemma AR (M=10, Wilcoxon vs real ctrl) | 946.87 | 1209.38 | 1209.38 | 1.0x / 1.0x / 1.0x | 3.08e+14 | 0.448 [0.435, 0.461] | 0.249 [0.202, 0.300] | 0.300 [0.252, 0.348] | -0.968 | 0.035 | 0.646 |
| CellGemma AR (M=10, |LFC| rank) | 946.87 | 1209.38 | 1209.38 | 1.0x / 1.0x / 1.0x | 3.08e+14 | 0.664 [0.639, 0.688] | 0.397 [0.359, 0.437] | 0.300 [0.252, 0.348] | -0.968 | 0.035 | 0.646 |
| CellGemma AR (M=3, |LFC|) | 284.06 | 284.06 | 284.06 | 4.3x / 4.3x / 3.3x | 9.24e+13 | 0.661 [0.635, 0.685] | 0.394 [0.356, 0.434] | 0.286 [0.240, 0.333] | -0.977 | N/A | N/A |
| CellGemma AR (M=1, |LFC|) | 94.69 | 94.69 | 94.69 | 12.8x / 12.8x / 10.0x | 3.08e+13 | 0.652 [0.626, 0.677] | 0.387 [0.349, 0.427] | 0.260 [0.217, 0.302] | -0.966 | N/A | N/A |
| Mean-Shift Prior Baseline | 0.00 | 0.00 | 0.00 | N/A | 0 | 0.661 [0.637, 0.683] | 0.389 [0.350, 0.430] | 0.273 [0.226, 0.319] | N/A | N/A | N/A |
| Flash-1Pass (Target: Prefix, blend=0.0) | 1.44 | 1.44 | 1.44 | 841.5x / 841.5x / 658.8x | 2.13e+13 | 0.547 [0.538, 0.556] | N/A | 0.241 [0.199, 0.283] | N/A | N/A | N/A |
| Flash-2Pass Softcapped (30·tanh, blend=0.0) | 1.63 | 1.63 | 1.63 | 741.1x / 741.1x / 580.3x | 2.13e+13 | 0.646 [0.621, 0.670] | N/A | 0.281 [0.239, 0.325] | N/A | N/A | N/A |
| Flash-2Pass + lstrip (K_src=250) | 0.36 | 0.36 | 0.36 | 3355.6x / 3355.6x / 2627.2x | 2.51e+12 | 0.652 [0.627, 0.677] | N/A | 0.209 [0.175, 0.243] | N/A | N/A | N/A |
| Flash-2Pass + lstrip (K_src=500) | 0.47 | 0.47 | 0.47 | 2564.1x / 2564.1x / 2007.5x | 4.84e+12 | 0.650 [0.624, 0.675] | N/A | 0.216 [0.181, 0.250] | N/A | N/A | N/A |
| Flash-2Pass + lstrip (K_src=1000, blend=0.0) | 0.86 | 0.86 | 0.86 | 1400.4x / 1400.4x / 1096.4x | 1.16e+13 | 0.652 [0.626, 0.678] | N/A | 0.258 [0.220, 0.297] | N/A | N/A | N/A |
| FlashCellGemma-2P (Pure Logits blend=0.0) | 1.63 | 1.63 | 1.63 | 741.1x / 741.1x / 580.3x | 2.13e+13 | 0.651 [0.625, 0.676] | 0.389 [0.352, 0.427] | 0.274 [0.235, 0.315] | -1.099 | 0.032 | 0.650 |
| FlashCellGemma-2P (Prior-Blended blend=0.25) | 1.63 | 1.63 | 1.63 | 741.1x / 741.1x / 580.3x | 2.13e+13 | 0.667 [0.640, 0.693] | 0.403 [0.366, 0.441] | 0.274 [0.235, 0.315] | -1.099 | 0.032 | 0.650 |
| FlashCellGemma-2P + Zero-Shot LPO Unified | 1.63 | 1.63 | 1.63 | 741.1x / 741.1x / 580.3x | 2.13e+13 | 0.651 [0.625, 0.676] | N/A | 0.268 [0.226, 0.310] | -1.067 | N/A | N/A |

## Table 1B. All Five Paired Active Screens (n = 96, incl. SciPlex 3 In-Corpus Assay Reference)

| Method | Seq. Latency (s) | 10-Cell Batched (s) | Shared-KV Latency (s) | Speedup vs AR M=10 (Shared-KV / 10-Cell / Seq) | Total FLOPs / Cond. | ROC-AUC [95% CI] | PR-AUC [95% CI] | Pearson Δ [95% CI] | DEG R² (k=20) | Overlap@100 | Dir. Match |
|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| CellGemma AR (M=10, Wilcoxon vs real ctrl) | 953.57 | 1082.72 | 1082.72 | 1.0x / 1.0x / 1.0x | 3.06e+14 | 0.449 [0.437, 0.461] | 0.221 [0.176, 0.267] | 0.260 [0.213, 0.309] | -0.819 | 0.034 | 0.632 |
| CellGemma AR (M=10, |LFC| rank) | 953.57 | 1082.72 | 1082.72 | 1.0x / 1.0x / 1.0x | 3.06e+14 | 0.655 [0.632, 0.677] | 0.354 [0.312, 0.397] | 0.260 [0.213, 0.309] | -0.819 | 0.034 | 0.632 |
| CellGemma AR (M=3, |LFC|) | 286.07 | 286.07 | 286.07 | 3.8x / 3.8x / 3.3x | 9.19e+13 | 0.651 [0.628, 0.675] | 0.351 [0.310, 0.393] | 0.249 [0.205, 0.295] | -0.826 | N/A | N/A |
| CellGemma AR (M=1, |LFC|) | 95.36 | 95.36 | 95.36 | 11.4x / 11.4x / 10.0x | 3.06e+13 | 0.643 [0.620, 0.667] | 0.345 [0.305, 0.386] | 0.226 [0.185, 0.267] | -0.817 | N/A | N/A |
| Mean-Shift Prior Baseline | 0.00 | 0.00 | 0.00 | N/A | 0 | 0.644 [0.622, 0.667] | 0.345 [0.301, 0.388] | 0.239 [0.197, 0.285] | N/A | N/A | N/A |
| Flash-1Pass (Target: Prefix, blend=0.0) | 1.42 | 1.42 | 1.42 | 764.9x / 764.9x / 673.7x | 2.11e+13 | 0.549 [0.539, 0.558] | N/A | 0.212 [0.174, 0.252] | N/A | N/A | N/A |
| Flash-2Pass Softcapped (30·tanh, blend=0.0) | 1.61 | 1.61 | 1.61 | 672.5x / 672.5x / 592.3x | 2.11e+13 | 0.649 [0.627, 0.672] | N/A | 0.250 [0.209, 0.292] | N/A | N/A | N/A |
| Flash-2Pass + lstrip (K_src=250) | 0.36 | 0.36 | 0.36 | 3008.8x / 3008.8x / 2649.9x | 2.51e+12 | 0.655 [0.632, 0.678] | N/A | 0.185 [0.152, 0.220] | N/A | N/A | N/A |
| Flash-2Pass + lstrip (K_src=500) | 0.47 | 0.47 | 0.47 | 2302.4x / 2302.4x / 2027.7x | 4.84e+12 | 0.653 [0.630, 0.678] | N/A | 0.190 [0.156, 0.226] | N/A | N/A | N/A |
| Flash-2Pass + lstrip (K_src=1000, blend=0.0) | 0.85 | 0.85 | 0.85 | 1275.0x / 1275.0x / 1123.0x | 1.14e+13 | 0.656 [0.632, 0.681] | N/A | 0.228 [0.189, 0.267] | N/A | N/A | N/A |
| FlashCellGemma-2P (Pure Logits blend=0.0) | 1.61 | 1.61 | 1.61 | 672.5x / 672.5x / 592.3x | 2.11e+13 | 0.655 [0.632, 0.679] | 0.350 [0.311, 0.389] | 0.244 [0.204, 0.285] | -0.927 | 0.032 | 0.634 |
| FlashCellGemma-2P (Prior-Blended blend=0.25) | 1.61 | 1.61 | 1.61 | 672.5x / 672.5x / 592.3x | 2.11e+13 | 0.669 [0.645, 0.694] | 0.362 [0.322, 0.402] | 0.244 [0.204, 0.285] | -0.927 | 0.032 | 0.634 |
| FlashCellGemma-2P + Zero-Shot LPO Unified | 1.61 | 1.61 | 1.61 | 672.5x / 672.5x / 592.3x | 2.11e+13 | 0.655 [0.632, 0.679] | N/A | 0.239 [0.201, 0.281] | -0.900 | N/A | N/A |


### Per-Dataset Stratified Breakdown (`Tahoe A549`, `SciPlex 3 In-Corpus Assay Ref`, `Replogle K562`, `Replogle RPE1`, `Norman 2-Gene`)

| Dataset | Holdout Tier | n | AR M=10 ROC-AUC (Wilcox) | AR M=10 ROC-AUC (|LFC|) | Flash-2P ROC-AUC (blend=0.0) | Flash-2P ROC-AUC (blend=0.25) | AR M=10 PR-AUC (Wilcox) | Flash-2P PR-AUC | AR M=10 Pearson Δ | Flash-2P Pearson Δ | Flash+LPO Pearson Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tahoe` | Unseen PIE Drug (45 lines) | 36 | 0.386 | 0.758 | 0.758 | 0.776 | 0.099 | 0.356 | 0.341 | 0.318 | 0.312 |
| `sciplex` | In-Corpus Assay Ref (Unreleased SFT Split) | 12 | 0.460 | 0.589 | 0.686 | 0.683 | 0.026 | 0.077 | -0.016 | 0.034 | 0.038 |
| `k562` | Unseen 4-Line Knockdown | 20 | 0.499 | 0.545 | 0.538 | 0.544 | 0.375 | 0.407 | 0.139 | 0.138 | 0.115 |
| `rpe1` | Unseen 4-Line Knockdown | 20 | 0.509 | 0.558 | 0.526 | 0.542 | 0.467 | 0.479 | 0.309 | 0.277 | 0.309 |
| `norman` | 2-Gene Unseen/One-Seen | 8 | 0.444 | 0.801 | 0.764 | 0.798 | 0.059 | 0.269 | 0.490 | 0.405 | 0.348 |

### Paired Non-Parametric Wilcoxon Signed-Rank Tests on Primary Unseen Panel (n = 84, BH FDR Corrected)

| Comparison | n | Mean A | Mean B | Mean Diff | Median Diff | Wilcoxon W | p-value | BH q-value |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ROC-AUC: Flash-2P (blend=0.0) vs AR-M10 (Wilcoxon) | 84 | 0.6509 | 0.4477 | +0.2031 | +0.2459 | 32.0 | 5.367e-15 | 1.991e-14 |
| ROC-AUC: Flash-2P (blend=0.0) vs AR-M10 (|LFC|) | 84 | 0.6509 | 0.6638 | -0.0130 | -0.0055 | 1241.0 | 1.526e-02 | 2.035e-02 |
| ROC-AUC: Flash-2P (blend=0.25) vs AR-M10 (Wilcoxon) | 84 | 0.6673 | 0.4477 | +0.2196 | +0.2759 | 15.0 | 2.931e-15 | 1.991e-14 |
| ROC-AUC: Flash-2P (blend=0.25) vs Flash-2P (blend=0.0) | 84 | 0.6673 | 0.6509 | +0.0164 | +0.0139 | 60.0 | 1.436e-14 | 3.446e-14 |
| PR-AUC: Flash-2P (blend=0.0) vs AR-M10 (Wilcoxon) | 84 | 0.3892 | 0.2486 | +0.1406 | +0.1128 | 38.0 | 6.636e-15 | 1.991e-14 |
| PR-AUC: Flash-2P (blend=0.0) vs AR-M10 (|LFC|) | 84 | 0.3892 | 0.3974 | -0.0082 | -0.0009 | 1577.0 | 3.536e-01 | 3.857e-01 |
| Pearson Delta: Flash-2P (blend=0.0) vs AR-M1 | 84 | 0.2739 | 0.2600 | +0.0138 | +0.0124 | 1210.0 | 1.034e-02 | 1.550e-02 |
| Pearson Delta: Flash-2P (blend=0.0) vs AR-M10 | 84 | 0.2739 | 0.2997 | -0.0259 | -0.0127 | 1044.0 | 9.508e-04 | 1.630e-03 |
| Pearson Delta: Flash-2P (blend=0.0) vs Mean Shift | 84 | 0.2739 | 0.2725 | +0.0013 | +0.0003 | 1751.0 | 8.795e-01 | 8.795e-01 |
| ROC-AUC: Uncapped vs Softcapped-30.0 (blend=0.0) | 84 | 0.6509 | 0.6462 | +0.0046 | +0.0030 | 277.0 | 1.752e-11 | 3.504e-11 |
| ROC-AUC: 2-Pass Signed vs 1-Pass Target Only (blend=0.0) | 84 | 0.6509 | 0.5465 | +0.1043 | +0.1203 | 28.0 | 4.658e-15 | 1.991e-14 |
| ROC-AUC: lstrip-Compacted vs Uncompacted Flash-2P | 84 | 0.6524 | 0.6509 | +0.0015 | +0.0024 | 1484.0 | 1.795e-01 | 2.154e-01 |

## Table 2A. Teacher-Decoder Functional Distillation Across 13 Domains (`UnifiedAssayDecoder` = `22,982` params vs. `13 × 2,619 = 34,047` native params)

| Held-Out Assay | Modality | Singleton Platform | Naive Cross R² | Same-Mod R² | Pooled No-Cov R² | Unified LODO R² [95% CI] | Unified LPO R² | LODO Pearson r |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `dong` | Cytokine | 0 | +0.213 | +0.213 | +0.684 | +0.526 [+0.461, +0.573] | +0.782 | 0.918 |
| `emeraldbay` | Chemical | 0 | -1.327 | -2.000 | -1.112 | +0.594 [+0.507, +0.671] | +0.451 | 0.787 |
| `hepg2` | Genetic | 0 | +0.254 | +0.825 | +0.878 | +0.921 [+0.899, +0.939] | -1.913 | 0.977 |
| `jurkat` | Genetic | 0 | +0.255 | +0.885 | +0.894 | +0.849 [+0.690, +0.936] | +0.618 | 0.980 |
| `k562` | Genetic | 0 | +0.231 | +0.780 | +0.827 | +0.892 [+0.864, +0.914] | +0.262 | 0.957 |
| `l1000` | Chemical | 1 | +0.208 | +0.061 | +0.363 | -0.962 [-1.287, -0.651] | -0.962 | 0.938 |
| `norman` | Genetic | 1 | +0.195 | +0.779 | +0.788 | +0.854 [+0.778, +0.907] | +0.854 | 0.964 |
| `parse` | Cytokine | 0 | +0.363 | +0.363 | +0.421 | +0.469 [+0.449, +0.486] | +0.495 | 0.928 |
| `rpe1` | Genetic | 0 | +0.225 | +0.765 | +0.820 | +0.893 [+0.816, +0.941] | -1.981 | 0.977 |
| `sciplex` | Chemical | 0 | -1.448 | -2.000 | -1.487 | +0.877 [+0.844, +0.903] | +0.748 | 0.957 |
| `tahoe` | Chemical | 0 | -1.119 | -2.000 | -0.450 | +0.784 [+0.760, +0.806] | +0.713 | 0.930 |
| `tisch` | Clinical | 1 | -0.554 | -0.554 | +0.400 | +0.259 [+0.151, +0.355] | +0.259 | 0.607 |
| `vcc` | Genetic | 1 | +0.151 | +0.677 | -0.100 | -1.678 [-1.769, -1.573] | -1.678 | 0.934 |

## Table 2B. Real Held-Out Post-Perturbation `.h5ad` Cross-Assay Reconstruction (`240` Real Conditions Across `6` Datasets)

| Dataset | Modality | n | Native R²_DEG | Unified LODO R²_DEG | Unified LPO R²_DEG | Same-Mod R²_DEG | Naive Cross R²_DEG | Pooled No-Cov R²_DEG | Native Top100 R² | LODO Top100 R² | Native Pearson Δ | LODO Pearson Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sciplex` | Chemical | 40 | +0.199 | -0.384 | +0.198 | -2.000 | -1.867 | -1.562 | +0.921 | +0.880 | 0.586 | 0.336 |
| `tahoe` | Chemical | 40 | +0.414 | -0.352 | -0.264 | -2.000 | -1.532 | -1.192 | +0.829 | +0.756 | 0.753 | 0.550 |
| `k562` | Genetic | 40 | +0.031 | +0.072 | +0.018 | +0.054 | +0.277 | +0.203 | -1.167 | -1.875 | 0.384 | 0.392 |
| `rpe1` | Genetic | 40 | +0.163 | +0.038 | -0.019 | +0.123 | +0.353 | +0.259 | -1.237 | -1.803 | 0.548 | 0.490 |
| `norman` | Genetic | 40 | -0.527 | -1.434 | -1.434 | -0.206 | -0.627 | -0.853 | +0.863 | +0.830 | 0.561 | 0.405 |
| `dong` | Cytokine | 40 | -1.239 | -0.173 | -0.999 | -0.834 | -0.834 | -0.892 | +0.665 | +0.933 | 0.719 | 0.591 |

**Dual LODO Wilcoxon Signed-Rank Tests:**

- `PartA_Distill_LODO_vs_Naive (520 probes)`: ΔR² = `+0.5869`, $p = 4.133e-33$, $q_{\mathrm{BH}} = 2.893e-32$.
- `PartA_Distill_LODO_vs_SameMod (520 probes)`: ΔR² = `+0.4987`, $p = 1.084e-24$, $q_{\mathrm{BH}} = 3.794e-24$.
- `PartA_Distill_LODO_vs_PooledNoCov (520 probes)`: ΔR² = `+0.1808`, $p = 7.834e-06$, $q_{\mathrm{BH}} = 1.371e-05$.
- `PartA_Distill_LODO_vs_Naive (N=13 assay means)`: ΔR² = `+0.5869`, $p = 6.812e-02$, $q_{\mathrm{BH}} = 9.371e-02$.
- `PartA_Distill_LODO_vs_SameMod (N=13 assay means)`: ΔR² = `+0.4987`, $p = 8.032e-02$, $q_{\mathrm{BH}} = 9.371e-02$.
- `PartA_Distill_LODO_vs_PooledNoCov (N=13 assay means)`: ΔR² = `+0.1808`, $p = 6.355e-01$, $q_{\mathrm{BH}} = 6.355e-01$.
- `PartA_Distill_LPO_vs_PooledNoCov (520 probes)`: ΔR² = `-0.3290`, $p = 3.078e-06$, $q_{\mathrm{BH}} = 7.182e-06$.
- `PartB_RealH5ad_LODO_vs_Naive (N=240)`: ΔR² = `+0.3329`, $p = 7.697e-05$, $q_{\mathrm{BH}} = 1.283e-04$.
- `PartB_RealH5ad_LODO_vs_SameMod (N=240)`: ΔR² = `+0.4382`, $p = 2.609e-07$, $q_{\mathrm{BH}} = 6.521e-07$.
- `PartB_RealH5ad_LODO_vs_PooledNoCov (N=240)`: ΔR² = `+0.3005`, $p = 1.747e-04$, $q_{\mathrm{BH}} = 2.184e-04$.
- `PartB_RealH5ad_LPO_vs_PooledNoCov (N=240)`: ΔR² = `+0.2559`, $p = 4.382e-01$, $q_{\mathrm{BH}} = 4.382e-01$.
- `PartB_RealH5ad_LODO_vs_Native (N=240)`: ΔR² = `-0.2125`, $p = 6.772e-09$, $q_{\mathrm{BH}} = 3.386e-08$.

## Table 3. Mondrian-CRC & Observable-Stratified Split-Conformal Coverage vs. Pooled / Gaussian + De-Confounded Hit Separation

| Nominal (1 - α) | Mondrian-CRC Top-100 DEG | Mondrian-CRC All-Gene | Mondrian-CRC Width | Mondrian-Obs Pred-Top-100 | Mondrian-Obs True-Top-100 | Mondrian-Obs Width | Pooled Top-100 DEG | AR M=10 Top-100 DEG |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.99 | 0.9997 | 1.0000 | 3.9249 | 0.9998 | 0.9984 | 2.3632 | 0.8277 | 0.1745 |
| 0.95 | 0.9922 | 0.9999 | 1.4398 | 0.9998 | 0.9984 | 2.3632 | 0.5212 | 0.1430 |
| 0.90 | 0.9582 | 0.9993 | 0.8058 | 0.9839 | 0.6627 | 0.3088 | 0.3594 | 0.1250 |
| 0.85 | 0.9159 | 0.9980 | 0.6368 | 0.9537 | 0.4645 | 0.2262 | 0.2772 | 0.1119 |
| 0.80 | 0.8652 | 0.9960 | 0.5338 | 0.8667 | 0.2888 | 0.1555 | 0.2179 | 0.1019 |
| 0.75 | 0.8151 | 0.9936 | 0.4775 | 0.8140 | 0.2505 | 0.1371 | 0.1719 | 0.0931 |
| 0.70 | 0.7604 | 0.9906 | 0.4242 | 0.7599 | 0.2245 | 0.1226 | 0.1373 | 0.0827 |
| 0.60 | 0.6485 | 0.9810 | 0.3499 | 0.6053 | 0.1685 | 0.0900 | 0.0893 | 0.0690 |
| 0.50 | 0.5312 | 0.9673 | 0.2944 | 0.5105 | 0.1402 | 0.0726 | 0.0571 | 0.0568 |

**De-Confounded Active-vs-Inert Hit Discovery Across Matched Strata:**

- **Stratified Conformal Null Power & Empirical FDR (`Bates et al., 2023` finite-sample bound):** With $n_{\text{null}} = 12$ inerts per modality ($p_{\min} = 1/(12+1) = 0.0769$), multiplicity-adjusted BH power at $q = 0.10$ is `0.0000` (`p_min` algebraic bound), whereas marginal conformal selection ($p \le 0.10$) on `matched_k562_genetic` achieves power = `0.1071` (`3/28` hits), FPR = `0.0000`, empirical FDR = `0.0000` (vs. matched all-A549+K562 marginal power = `0.0526` at FDR = `0.2000`, and heuristic `AR Z > 1.96` empirical FDR = `0.0000`).
- **All 128 Test Conditions Raw KL (`RPE1` excluded from `Eq. M.15 Z` due to `0` inert controls):** Flash `kl_unif` ROC-AUC=`0.5254`, PR-AUC=`0.7809`, Stratified Conformal ROC-AUC=`0.5256`, AR `t-stat` ROC-AUC=`0.6615`.
- **Matched A549+K562 Conditions (76 Active vs. 32 Inert, excl. 0-inert RPE1):** Flash `kl_unif` ROC-AUC=`0.6583`, M.15 Z ROC-AUC=`0.6299`, PR-AUC=`0.7934` vs. AR M=10 `Eq. M.15` Z ROC-AUC=`0.7278`, PR-AUC=`0.8616`.
- **SciPlex 3 A549 Dose-Matched (12 Active vs. 16 Inert):** Flash `kl_unif` ROC-AUC=`0.1667`, M.15 Z ROC-AUC=`0.1667`, PR-AUC=`0.3029` vs. AR M=10 `Eq. M.15` Z ROC-AUC=`0.6667`, PR-AUC=`0.6368`.
- **All A549 Chemical (48 Active vs. 16 Inert):** Flash `kl_unif` ROC-AUC=`0.5391`, M.15 Z ROC-AUC=`0.5391`, PR-AUC=`0.7401` vs. AR M=10 `Eq. M.15` Z ROC-AUC=`0.9167`, PR-AUC=`0.9747`.
- **K562 Genetic (28 Active vs. 16 Real 0-DEG Inert):** Flash `kl_unif` ROC-AUC=`0.7232`, M.15 Z ROC-AUC=`0.7232`, PR-AUC=`0.8475` vs. AR M=10 `Eq. M.15` Z ROC-AUC=`0.5357`, PR-AUC=`0.7197`.
