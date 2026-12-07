# Supplementary Information: FlashCellGemma: Single-Pass Logit Readout and Conformal Calibration for Autoregressive Virtual-Cell Models

<div class="author-header">
<div class="author-name">João Rocha-Gomes, MD, MSc<sup>1,*</sup></div>
<div class="affil-line"><sup>1</sup> RISE-Health, Faculty of Medicine, University of Porto, Alameda Prof. Hernâni Monteiro, 4200-319 Porto, Portugal</div>
<div class="corresp-line"><sup>*</sup> Correspondence: <a href="mailto:jngomes@med.up.pt">jngomes@med.up.pt</a> · ORCID: <a href="https://orcid.org/0000-0002-8306-4952">0000-0002-8306-4952</a></div>
</div>

---

## Supplementary Note S1: Token Vocabulary and Architecture Audit

All tokenization and model geometry constants supporting **Sections 2.1–2.2** and **Figure 1** of the main manuscript (*FlashCellGemma: Single-Pass Logit Readout and Conformal Calibration for Autoregressive Virtual-Cell Models*) were measured directly from `shared/hf_assets/tokenizer.json`, `config.json`, `results/gene_token_registry.json`, and `src/flash_cellgemma/logit_extractor.py`. Because Gemma 4 E4B maps every protein-coding human gene to a single token ID, full-transcriptome probabilities can be extracted in two single-token forward passes without generating text:

- **Total Model Vocabulary:** `vocab_size = 282,240`, partitioned into:
  1. 262,144 base Gemma 4 tokens (`0..262,143`),
  2. 19,881 extended single-token HGNC protein-coding gene symbols (`262,144..282,024`, e.g., `OXSM = 262144`, `KBTBD7 = 262145`, `PKDREJ = 262146`), and
  3. 215 unused padding token slots (`282,025..282,239`).
- **Base-Vocabulary Single-Token Genes (163 symbols):** Intersecting canonical HGNC symbols with base tokens `< 262,144` yields 163 pre-existing single-token symbols (`ACE`, `ADA`, `ADM`, `AFP`, `ALK`, `ANG`, etc.), giving 19,881 + 163 = 20,044 total single-token HGNC symbols (19,721 represented in the official `ExpressionDecoder` gene set: 19,561 extended + 160 base).
- **Consumer GPU Memory Profile (RTX 5060 Laptop GPU, 8 GB VRAM, 31.6 GB RAM):**
  - 4-bit NF4 base weights in VRAM: 3.26 GiB;
  - Peak active VRAM during `2 × 5` distinct-control-cell batched M=10 generation (`max_new_tokens = 1,024`, left-padded prefill equivalence verified `max |d_logit| = 0.0000 <= 0.15`): 7.39 GiB;
  - Host-RAM Per-Layer Embedding table (`embed_tokens_per_layer`): 6.07 GB, streamed via zero-sync host slice lookup at 21.5 KB/token.
- **Exact Special Sign Tokens & Whitespace Compaction:** Prefix markers `+` (900), `-` (753), spacer `▁` (236743), newline (107), start/end turn (105/106). Stripping inter-gene spacer tokens (`compact_gene_whitespace=True`) lowers mean held-out prompt length from 4,465 to 2,467 tokens on *n* = 84 unseen (4,427 to 2,429 across *n* = 96), delivering a 1.89×–1.90× prefill latency speedup.

---

## Supplementary Note S2: Stratified Screen Results and Paired Statistical Tests (*n* = 84 Unseen; *n* = 96 Paired Active)

**Supplementary Table S1** breaks down ranking and correlation performance across all five perturbation screens (*n* = 96 paired active perturbations total). We separate the 12 SciPlex 3 drugs as an in-corpus assay reference because SciPlex 3 compounds appear in CellGemma's released fine-tuning corpus under an undisclosed split, leaving 84 strictly unseen zero-shot perturbations for primary significance testing (**Table 1** and **Supplementary Table S2**). **Supplementary Table S2** reports paired two-sided Wilcoxon signed-rank tests with Benjamini–Hochberg FDR correction across the 84 unseen perturbations.

### Supplementary Table S1 | Per-Dataset Stratified Performance Across 5 Held-Out Perturbation Screens (*n* = 96)

| Dataset (Holdout Tier, *n*) | AR M=10 ROC (Wilcox) | AR M=10 ROC (Mean LFC) | Flash-2P ROC (β=0.0) | Flash-2P ROC (β=0.25) | AR M=10 PR (Wilcox) | Flash-2P PR | AR M=10 Pearson Δ | Flash-2P Pearson Δ | Flash + LPO Pearson Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tahoe (Unseen PIE Drug, 36) | 0.386 | 0.758 | 0.758 | 0.776 | 0.099 | 0.356 | 0.341 | 0.318 | 0.312 |
| SciPlex 3 (In-Corpus Assay Ref*, 12) | 0.460 | 0.589 | 0.686 | 0.683 | 0.026 | 0.077 | -0.016 | 0.034 | 0.038 |
| K562 (Unseen 4-Line KD, 20) | 0.499 | 0.545 | 0.538 | 0.544 | 0.375 | 0.407 | 0.139 | 0.138 | 0.115 |
| RPE1 (Unseen 4-Line KD, 20) | 0.509 | 0.558 | 0.526 | 0.542 | 0.467 | 0.479 | 0.309 | 0.277 | 0.309 |
| Norman (2-Gene Unseen/One-Seen, 8) | 0.444 | 0.801 | 0.764 | 0.798 | 0.059 | 0.269 | 0.490 | 0.405 | 0.348 |

### Supplementary Table S2 | Paired Non-Parametric Wilcoxon Signed-Rank Tests on Primary Unseen Zero-Shot Panel (*n* = 84, BH-FDR)

| Comparison | Mean A | Mean B | Mean Diff | Median Diff | Wilcoxon W | p-value | BH q-value |
|---|---:|---:|---:|---:|---:|---:|---:|
| ROC-AUC: Flash-2P (β=0.0) vs. AR-M10 (Wilcoxon) | 0.6509 | 0.4477 | +0.2031 | +0.2459 | 32.0 | $5.367 \times 10^{-15}$ | $1.991 \times 10^{-14}$ |
| ROC-AUC: Flash-2P (β=0.0) vs. AR-M10 (Mean LFC) | 0.6509 | 0.6638 | -0.0130 | -0.0055 | 1241.0 | $1.526 \times 10^{-2}$ | $2.035 \times 10^{-2}$ |
| ROC-AUC: Flash-2P (β=0.25) vs. AR-M10 (Wilcoxon) | 0.6673 | 0.4477 | +0.2196 | +0.2759 | 15.0 | $2.931 \times 10^{-15}$ | $1.991 \times 10^{-14}$ |
| ROC-AUC: Flash-2P (β=0.25) vs. Flash-2P (β=0.0) | 0.6673 | 0.6509 | +0.0164 | +0.0139 | 60.0 | $1.436 \times 10^{-14}$ | $3.446 \times 10^{-14}$ |
| PR-AUC: Flash-2P (β=0.0) vs. AR-M10 (Wilcoxon) | 0.3892 | 0.2486 | +0.1406 | +0.1128 | 38.0 | $6.636 \times 10^{-15}$ | $1.991 \times 10^{-14}$ |
| PR-AUC: Flash-2P (β=0.0) vs. AR-M10 (Mean LFC) | 0.3892 | 0.3974 | -0.0082 | -0.0009 | 1577.0 | $3.536 \times 10^{-1}$ | $3.857 \times 10^{-1}$ |
| Pearson Δ: Flash-2P (β=0.0) vs. AR-M1 | 0.2739 | 0.2600 | +0.0138 | +0.0124 | 1210.0 | $1.034 \times 10^{-2}$ | $1.550 \times 10^{-2}$ |
| Pearson Δ: Flash-2P (β=0.0) vs. AR-M10 | 0.2739 | 0.2997 | -0.0259 | -0.0127 | 1044.0 | $9.508 \times 10^{-4}$ | $1.630 \times 10^{-3}$ |
| Pearson Δ: Flash-2P (β=0.0) vs. Mean-Shift | 0.2739 | 0.2725 | +0.0013 | +0.0003 | 1751.0 | $8.795 \times 10^{-1}$ | $8.795 \times 10^{-1}$ |
| ROC-AUC: Uncapped vs. Softcapped-30.0 (β=0.0) | 0.6509 | 0.6462 | +0.0046 | +0.0030 | 277.0 | $1.752 \times 10^{-11}$ | $3.504 \times 10^{-11}$ |
| ROC-AUC: 2-Pass Signed vs. 1-Pass Target Only (β=0.0) | 0.6509 | 0.5465 | +0.1043 | +0.1203 | 28.0 | $4.658 \times 10^{-15}$ | $1.991 \times 10^{-14}$ |
| ROC-AUC: lstrip-Compacted vs. Uncompacted Flash-2P | 0.6524 | 0.6509 | +0.0015 | +0.0024 | 1484.0 | $1.795 \times 10^{-1}$ | $2.154 \times 10^{-1}$ |

---

## Supplementary Note S3: 13-Domain Distillation and Real `.h5ad` Decoder Transfer Tables

**Supplementary Tables S3 and S4** support **Section 2.3**, **Section 4.2**, and **Figures 3–4**. In Part A (**Supplementary Table S3**), models are distilled against the outputs of the 13 pretrained Stage-2 decoder MLPs across 520 probe conditions under two out-of-domain protocols: **leave-one-dataset-out (LODO)**, which withholds one target dataset while keeping related assays in training, and **leave-platform-out (LPO)**, which withholds all sister cell lines sharing an assay family. Singleton platforms with distinct dynamic ranges (marked with `Singleton Platform = 1`) have identical LODO and LPO splits. Part B (**Supplementary Table S4**) tests direct reconstruction error on 240 held-out experimental `.h5ad` perturbation profiles across six datasets.

### Supplementary Table S3 | Part A: 13-Domain Teacher-MLP Functional Distillation (520 Probe Conditions; `UnifiedAssayDecoder` = 22,982 params)

| Held-Out Domain | Modality | Singleton Platform | Naive Cross $R^2$ | Same-Mod $R^2$ | Pooled No-Cov $R^2$ | Unified LODO $R^2$ [95% CI] | Unified LPO $R^2$ | LODO Pearson *r* |
|---|---|---:|---:|---:|---:|---|---:|---:|
| Dong | Cytokine | 0 | +0.213 | +0.213 | +0.684 | +0.526 [+0.461, +0.573] | +0.782 | 0.918 |
| EmeraldBay | Chemical | 0 | -1.327 | -2.000 | -1.112 | +0.594 [+0.507, +0.671] | +0.451 | 0.787 |
| HepG2 | Genetic | 0 | +0.254 | +0.825 | +0.878 | +0.921 [+0.899, +0.939] | -1.913 | 0.977 |
| Jurkat | Genetic | 0 | +0.255 | +0.885 | +0.894 | +0.849 [+0.690, +0.936] | +0.618 | 0.980 |
| K562 | Genetic | 0 | +0.231 | +0.780 | +0.827 | +0.892 [+0.864, +0.914] | +0.262 | 0.957 |
| L1000 | Chemical | 1 | +0.208 | +0.061 | +0.363 | -0.962 [-1.287, -0.651] | -0.962 | 0.938 |
| Norman | Genetic | 1 | +0.195 | +0.779 | +0.788 | +0.854 [+0.778, +0.907] | +0.854 | 0.964 |
| Parse | Cytokine | 0 | +0.363 | +0.363 | +0.421 | +0.469 [+0.449, +0.486] | +0.495 | 0.928 |
| RPE1 | Genetic | 0 | +0.225 | +0.765 | +0.820 | +0.893 [+0.816, +0.941] | -1.981 | 0.977 |
| SciPlex 3 | Chemical | 0 | -1.448 | -2.000 | -1.487 | +0.877 [+0.844, +0.903] | +0.748 | 0.957 |
| Tahoe | Chemical | 0 | -1.119 | -2.000 | -0.450 | +0.784 [+0.760, +0.806] | +0.713 | 0.930 |
| TISCH2 | Clinical | 1 | -0.554 | -0.554 | +0.400 | +0.259 [+0.151, +0.355] | +0.259 | 0.607 |
| VCC | Genetic | 1 | +0.151 | +0.677 | -0.100 | -1.678 [-1.769, -1.573] | -1.678 | 0.934 |
| **Mean (*N*=13)** | N/A | N/A | **-0.181** | **-0.093** | **+0.225** | **+0.406** | **-0.104** | **0.912** |

### Supplementary Table S4 | Part B: Real Held-Out `.h5ad` Reconstruction (*N* = 240 Real Conditions Across 6 Datasets)

| Dataset | Modality | *n* | Native $R^2_{\mathrm{DEG}}$ | Unified LODO $R^2_{\mathrm{DEG}}$ | Unified LPO $R^2_{\mathrm{DEG}}$ | Same-Mod $R^2_{\mathrm{DEG}}$ | Naive Cross $R^2_{\mathrm{DEG}}$ | Pooled No-Cov $R^2_{\mathrm{DEG}}$ | Native Top100 $R^2$ | LODO Top100 $R^2$ | Native Pearson Δ | LODO Pearson Δ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SciPlex 3 | Chemical | 40 | +0.199 | -0.384 | +0.198 | -2.000 | -1.867 | -1.562 | +0.921 | +0.880 | 0.586 | 0.336 |
| Tahoe | Chemical | 40 | +0.414 | -0.352 | -0.264 | -2.000 | -1.532 | -1.192 | +0.829 | +0.756 | 0.753 | 0.550 |
| K562 | Genetic | 40 | +0.031 | +0.072 | +0.018 | +0.054 | +0.277 | +0.203 | -1.167 | -1.875 | 0.384 | 0.392 |
| RPE1 | Genetic | 40 | +0.163 | +0.038 | -0.019 | +0.123 | +0.353 | +0.259 | -1.237 | -1.803 | 0.548 | 0.490 |
| Norman | Genetic | 40 | -0.527 | -1.434 | -1.434 | -0.206 | -0.627 | -0.853 | +0.863 | +0.830 | 0.561 | 0.405 |
| Dong | Cytokine | 40 | -1.239 | -0.173 | -0.999 | -0.834 | -0.834 | -0.892 | +0.665 | +0.933 | 0.719 | 0.591 |

---

## Supplementary Note S4: Matched Active-versus-Inert Hit Discovery

**Supplementary Table S5** complements **Table 2**, **Section 2.4**, **Section 4.3**, and **Figure 5** by testing how well perturbation-level summary statistics distinguish active perturbations from true zero-DEG negative controls (`is_active = 0`). Replogle RPE1 is excluded from matched Eq. M.15 Z-scoring (*n* = 108 matched vs. *n* = 128 total) because Replogle's RPE1 screen profiled essential genes and contains zero inert knockdowns.

### Supplementary Table S5 | De-Confounded Matched Active-vs-Inert Hit Discovery (*n* = 128 Test Conditions; *n* = 108 Matched A549 + K562)

| Matched Evaluation Stratum | *n* (Act / Inert) | Flash Logit KL ROC-AUC | Flash Eq. M.15 Z ROC-AUC | Flash Logit KL PR-AUC | AR M=10 Eq. M.15 Z ROC-AUC | AR M=10 Eq. M.15 Z PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Raw Test Panel (A549, K562, RPE1; excl. RPE1 from Eq. M.15) | 128 (96 / 32) | 0.5254 | N/A | 0.7809 | N/A | N/A |
| Matched A549 + K562 Panel | 108 (76 / 32) | 0.6583 | 0.6299 | 0.7934 | 0.7278 | 0.8616 |
| Matched SciPlex 3 A549 Dose-Controlled | 28 (12 / 16) | 0.1667 | 0.1667 | 0.3029 | 0.6667 | 0.6368 |
| All A549 Chemical (Tahoe + SciPlex vs. A549 Inert) | 64 (48 / 16) | 0.5391 | 0.5391 | 0.7401 | 0.9167 | 0.9747 |
| **Matched K562 Genetic (KD / CRISPRa vs. Real 0-DEG)** | **44 (28 / 16)** | **0.7232** | **0.7232** | **0.8475** | 0.5357 | 0.7197 |

With $n_{\mathrm{null}} = 12$ real inert calibration controls per modality ($p_{\min} = 1/13 = 0.07692$), multiplicity-adjusted BH power at $q = 0.10$ equals 0.0000 (Bates et al., 2023 [Ref. 23] bound). Under marginal conformal selection ($p \le 0.10$), Flash inside matched K562 genetic screens detects 3/28 (10.71%) hits at 0.00% empirical FPR and 0.00% empirical FDR (5.26% power and 20.00% FDR across all A549 + K562).

---

## Reproducibility Ledger

All scripts, checkpoints, and outputs are self-contained inside `https://github.com/jonugos/flash-cellgemma` (Zenodo Concept DOI `https://doi.org/10.5281/zenodo.24902490`; v1.0.0 `https://doi.org/10.5281/zenodo.24902491`):
- `src/setup_fonts.py`: Automated static DM Sans font installation (`assets/fonts/`).
- `src/prepare_real_eval_splits.py`: Training-disjoint 200-condition evaluation split builder (`results/eval_split_manifest.json`).
- `src/flash_cellgemma/{logit_extractor,unified_decoder,conformal,metrics}.py`: Core single-pass extractor, `UnifiedAssayDecoder`, full-gene `MondrianConformalCalibrator`, `MondrianRiskControlCalibrator`, `PerturbationNullCalibrator`, and `cell-eval` metrics.
- `src/run_lodo_decoder_benchmark.py`: 13-domain cross-assay distillation (520 probes) and real `.h5ad` LODO transfer (240 conditions across 6 datasets).
- `src/run_gpu_cellgemma_benchmark.py`: Paired RTX 5060 benchmark across 200 conditions (`max_new_tokens = 1,024`, M=10 distinct control cells).
- `src/export_master_tables.py` & `src/generate_figures.py`: Generates `results/master_statistical_tables.md` and `figures/fig1..fig5.{pdf,png}` (`Type3 = 0`, `PGothic = 0`).
