# FlashCellGemma: Single-Pass Logit Readout and Conformal Calibration for Autoregressive Virtual-Cell Models

<div class="author-header">
<div class="author-name">João Rocha-Gomes, MD, MSc<sup>1,*</sup></div>
<div class="affil-line"><sup>1</sup> RISE-Health, Faculty of Medicine, University of Porto, Alameda Prof. Hernâni Monteiro, 4200-319 Porto, Portugal</div>
<div class="corresp-line"><sup>*</sup> Correspondence: <a href="mailto:jngomes@med.up.pt">jngomes@med.up.pt</a> · ORCID: <a href="https://orcid.org/0000-0002-8306-4952">0000-0002-8306-4952</a></div>
</div>

---

## Abstract

Autoregressive transcriptomic models such as CellGemma predict perturbation responses by generating a short text list of altered genes (`+GENE`, `-GENE`) over a single-token vocabulary of human genes. In practice, that design creates three practical bottlenecks: leaving ~19,000 ungenerated genes clamped at exact zero creates large tie blocks that break genome-wide rank metrics (0.493 ROC-AUC on unseen Tahoe perturbations); generating 10 stochastic rollouts of 1,024–8,192 tokens takes ~$3 \times 10^{14}$ FLOPs per condition; and 13 isolated dataset-specific decoders fail when transferred across sequencing depths ($R^2 \le -2.0$). Here we present **FlashCellGemma**, a training-free inference, decoding, and uncertainty calibration framework evaluated across 200 training-disjoint conditions (72 calibration and 128 test conditions paired against full 10-rollout generation = 1,280 sequences). We keep **84 strictly unseen zero-shot active perturbations** across Tahoe A549, Replogle K562/RPE1, and Norman CRISPRa separate from 12 in-corpus SciPlex 3 assay-reference drugs and 32 true zero-DEG inert controls. First, instead of sampling text rollouts, we read all ~20,000 gene probabilities directly in two cached forward passes (`+` and `-`, `Flash-2P`), strip redundant whitespace tokens between gene names, stream Gemma 4's 6.07 GB per-layer embedding table from host RAM, and bypass 18 cache-sharing upper layers during sequence prefill. On unseen screens, this runs inside 7.39 GiB peak VRAM on a consumer 8 GB GPU at a **741.1× to 1,400.4× wall-clock speedup** (1.63 s uncompacted; 0.86 s compacted vs. 1,209.38 s 10-cell batched and 946.87 s sequential 10-rollout generation). Pure two-pass logits raise unseen genome-wide ROC-AUC from **0.448 [0.435, 0.461]** (AR Wilcoxon) to **0.651 [0.625, 0.676]** ($\Delta = +0.203, W = 32.0, p = 5.37 \times 10^{-15}$) and **0.667 [0.640, 0.693]** with 0.25 prior blending (0.655 and 0.669 across all 96 active test screens), matching 10-rollout PR-AUC (0.389 vs. 0.397, $p = 0.354$) and beating 1-rollout Pearson Δ (0.274 vs. 0.260, $p = 1.03 \times 10^{-2}$). Second, a single 22,982-parameter **UnifiedAssayDecoder** (1.48× smaller than 34,047 native parameters) conditioned on control dispersion and sequencing depth beats unconditioned transfer across 240 held-out `.h5ad` profiles ($\Delta R^2_{\text{DEG}} = +0.301$ vs. pooled no-covariates, $p = 1.75 \times 10^{-4}$; $+0.438$ vs. same-modality transfer, $p = 2.61 \times 10^{-7}$). Third, full-gene Mondrian Conformal Risk Control (**Mondrian-CRC**) reaches **95.82% empirical Top-100 true DEG coverage** (99.93% all-gene) at a 90% nominal target, compared with 35.94% for pooled split conformal and 12.50% for 10-rollout Gaussian intervals. Matched single-pass logit concentration separates active K562 knockdowns from true inert perturbations (**ROC-AUC = 0.7232**, PR-AUC = 0.8475 vs. 0.5357 for 10-rollout Z-scores), while showing lower sensitivity on subtle A549 chemical screens (SciPlex AUC = 0.1667 vs. 0.6667).

---

## 1. Introduction

Language models adapted for single-cell transcriptomics, pioneered by CellGemma [1] on Gemma 4 E4B and C2S-Scale [2] alongside virtual-cell models such as Geneformer [3], scGPT [4], and scFoundation [5] (reviewed in [6]), represent an unperturbed cell by listing its top active gene names in rank order ("cell sentences"). Given that prompt, the model generates a list of upregulated (`+GENE`) and downregulated (`-GENE`) responders. While this design predicts expression changes well on top differentially expressed genes (DEGs) when paired with dataset-specific decoders, CellGemma's report [1] and independent audits [7] identify three practical barriers to routine use:

1. **Genome-Wide Ranking Collapse:** On threshold-free full-transcriptome tests (Report Fig. 2a, Tables A.12–A.13 of [1]), CellGemma trailed dense baselines (ROC-AUC Normalized Recovery 0.093 vs. 0.408 for scGPT [4] and 0.400 for Tx1-3B; 0.493 ROC-AUC on unseen Tahoe perturbations [8], near 0.50 chance). The cause is mechanical: autoregressive rollouts list only a few hundred changed genes and clamp the remaining ~19,000 genes to zero, creating huge tie blocks that break Wilcoxon rank tests even when internal probabilities still order those genes.
2. **Slow Multi-Rollout Sampling and Redundant Tokens:** Estimating prediction uncertainty and average shifts requires generating 1,024–8,192 tokens across 10 rollouts per condition (~$3.08 \times 10^{14}$ FLOPs/condition), slowed further by a tokenizer setting that inserts a separate blank-space token before almost every gene symbol and nearly doubles prompt length.
3. **Brittle Assay Decoders and Under-Covered Error Bars:** Stage 2 trains 13 isolated MLPs (`decoders/tahoe` [8], `sciplex` [9], `l1000` [10], `k562`, `rpe1`, `hepg2`, `jurkat` [11], `norman` [12], `dong` [13], `parse`, `emeraldbay`, `tisch` [14], `vcc` [15]) across assays spanning an 11.0-fold range in baseline dispersion ($\sigma_{x,\text{base}}$ from 0.250 in SciPlex 3 to 2.743 in L1000), a 59.5-fold range in mean baseline expression, and a 208-fold range in average shift amplitude. Applying one dataset's decoder to another fails ($R^2 \le -2.0$), while standard deviations across 10 rollouts yield Gaussian intervals that cover only ~12.5% of true Top-100 DEGs.

Checking CellGemma's tokenizer and model layout points to a simple fix. Gemma 4 E4B adds 19,881 extended protein-coding HGNC gene tokens to its 282,240-token vocabulary alongside 163 genes already present as single tokens in the base vocabulary (`ACE`, `ADA`, `ADM`, `AFP`, `ALK`, `ANG`, etc.), giving **20,044 single-token human genes** (19,721 present in the official decoder gene set: 19,561 extended + 160 base; **Supplementary Note S1**). Because every human gene occupies a dedicated vocabulary ID, we can read full-transcriptome probabilities directly in **two single-token forward passes** (`Target:` `+` and `Target: +` $g_1^+$ `−`) without generating a single text rollout:

1. **Spacer Compaction, Host-RAM Embedding Streaming, and 2-Pass Logit Readout (Section 2.1, Section 2.2, Fig. 1, Table 1):** Removing blank-space tokens between genes cuts unseen prompt lengths nearly in half (4,465 to 2,467 tokens; 1.89× prefill speedup). Streaming Gemma 4's 6.07 GB Per-Layer Embedding table from host RAM and skipping upper-layer prefill computations runs within 7.39 GiB VRAM at **741×–1,400× speedup**, raising unseen genome-wide ROC-AUC from **0.448 to 0.651** (0.667 with 0.25 prior blending; **Section 4.1**, **Fig. 2**).
2. **Unified Assay-Conditioned Decoding (Section 2.3, Fig. 3, Fig. 4):** One 22,982-parameter **UnifiedAssayDecoder** conditioned on unperturbed control statistics replaces all 13 separate MLPs (34,047 total parameters) and improves transfer across 240 held-out `.h5ad` profiles ($\Delta R^2_{\text{DEG}} = +0.301$ to $+0.438, q_{\mathrm{BH}} \le 2.18 \times 10^{-4}$; **Section 4.2**), while distinguishing teacher-MLP distillation ($N=13$ assay-level $p = 0.068$–$0.636$) from real expression accuracy.
3. **Full-Gene Conformal Risk Control and Null Calibration (Section 2.4, Table 2, Fig. 5):** Calibrating intervals across full expressed-gene arrays (without sub-sampling quiet background genes) lifts predicted Top-100 DEG coverage to **98.39%** (**Mondrian-Obs** [16]) and maintains **95.82%** empirical true Top-100 DEG coverage at a 90% nominal target (**Mondrian-CRC** [17]), compared with 12.50% for 10-rollout Gaussian bounds. Calibrating logit concentration against matched inert controls separates active K562 genetic hits (**ROC-AUC = 0.7232**, PR-AUC = 0.8475; **Section 4.3**) while clearly exposing lower sensitivity on subtle A549 drug screens.

While broader benchmark audits [7] investigate residual formulation shortcuts, literature bias in knowledge graphs, clinical cohort confounding, and healthy-organ target safety, this study focuses orthogonally on fixing inference speed, genome-wide ranking collapse, cross-assay decoder transfer, and calibrated uncertainty quantification without retraining model weights (**Section 5**).

---

## 2. Methods

### 2.1 Running on 8 GB Consumer GPUs (`FlashCellGemma`)

CellGemma builds on Gemma 4 E4B (42 transformer layers: 35 sliding-window layers of window 512 and head dimension 256 interleaved with 7 global attention layers of head dimension 512; hidden width 2,560; GeGLU width 10,240; 8 query and 2 key-value heads; plus 18 upper layers that share key-value caches with layer 23; **Supplementary Note S1**). Under 4-bit NormalFloat (NF4) double quantization [18] (`load_in_4bit=True`), GPU model weights fit in 3.26 GiB, whereas the `embed_tokens_per_layer` lookup table alone spans 6.07 GB (`282,240 × 42 × 256` in `bfloat16`) and overflows an 8 GB GPU. Naive CPU offload slows inference by copying all 6.07 GB across the PCIe bus on every token. Instead, we pin token IDs in host RAM and transfer only the vectors needed for the current prompt (`21.5 KB/token`, $O(L)$ bandwidth) via a zero-synchronization CPU slice lookup. Setting `logits_to_keep=1` further restricts full-sequence states to layers 0–23 and slices to `(1, 2560)` before entering the 18 cache-sharing upper layers (**Fig. 1a**). Together, both 10-cell batched generation and single-pass extraction run within 7.39 GiB peak VRAM on an 8 GB RTX 5060 Laptop GPU.

### 2.2 Whitespace Compaction and Two-Pass Logit Extraction

Inspecting `shared/hf_assets/tokenizer.json` reveals that all 19,881 extended HGNC gene symbols share the SentencePiece [19] setting `lstrip: false`. Separating gene symbols with spaces therefore inserts a standalone spacer token (`ID 236743`) before almost every extended gene, inflating unseen prompts from 2,467 to 4,465 tokens (2,429 to 4,427 across all 96 active screens). Stripping spaces between genes after `"Control: "` and `"Target: "` keeps every gene mapped to its exact single token ID across all 20,044 genes while accelerating prefill 1.89×–1.90× (1.63 s to 0.86 s; **Fig. 1b**, **Table 1**).

To score every gene across the transcriptome without generating text (**Fig. 1a**), `FlashCellGemma` runs two single-token forward passes sharing the prompt KV cache:
1. **Pass 1 (`+` Directional Gate):** Evaluates `+` (`ID 900`), removes Gemma 4's `final_logit_softcapping = 30.0` tanh bound to read linear logits $\mathbf{z}^+ = W_G \mathbf{h}_+ \in \mathbb{R}^{G}$, and yields $\log P(g \mid \text{prompt}, \text{'+'})$. Gate probabilities $P(\text{'+'}), P(\text{'-'}), P(\text{'<turn|>'})$ are read simultaneously at `Target:`.
2. **Pass 2 (`-` Conditional Gate):** Advances through the top predicted upregulated gene $g_1^+ = \arg\max_g z_g^+$ followed by `'▁-'` (`ID 753`) (matching CellGemma's training order of listing upregulated genes before downregulated genes) to extract $\mathbf{z}^- = W_G \mathbf{h}_-$ and $\log P(g \mid \text{prompt}, g_1^+, \text{'-'})$. Conditioning Pass 2 on $g_1^+$ avoids the ranking drop seen when reading `Target:` in one pass (**Section 4.1**).

Overall responsiveness and direction probabilities combine as an exact two-branch Bayes mixture:
$$q_g = w_+ \, P(g \mid \text{prompt}, \text{'+'}) + w_- \, P(g \mid \text{prompt}, g_1^+, \text{'-'}), \qquad u_g = \frac{w_+ \, P(g \mid \text{prompt}, \text{'+'})}{q_g + \epsilon},$$
giving each expressed gene a continuous Plackett–Luce rank score [20] $S_g = \log(q_g + \epsilon)$. Where noted, optional control blending $S_g(\beta) = (1 - \beta) Z(S_g) + \beta Z(|\bar{\Delta}_g|)$ combines logit scores with the empirical mean shift, defaulting to $\beta = 0.0$ (pure LLM logits).

![Figure 1: FlashCellGemma architecture, token compaction, and Pareto speed/ranking curves](../figures/Fig1_architecture_pareto.png)

> **Figure 1 | FlashCellGemma single-pass design and speed–accuracy Pareto frontiers.** **a**, Three-step pipeline: (01) removing inter-gene spacer tokens compacts 4,427-token prompts (4,465 unseen) to 2,429 tokens (2,467 unseen; ~1.9× prefill speedup) across 20,044 single-token HGNC genes; (02) host-pinned Per-Layer Embedding lookup streams 21.5 KB/tok while `logits_to_keep=1` slices states before the 18 cache-sharing upper layers; (03) two-pass `+` and $g_1^+$ `−` probing replaces multi-token rollouts. **b**, Wall-clock latency vs. transcriptome Pearson Δ (± s.e.m., *n* = 96 active perturbations on RTX 5060 8 GB): Flash-2P (1.61 s) and Flash-2P + lstrip (0.85 s) run 672×–734× and 1,275×–1,440× faster than AR M=10 (741× / 1,400× on *n* = 84 unseen). **c**, Compute FLOPs (1 MAC = 2 FLOPs) vs. genome-wide ROC-AUC Pareto frontier.

### 2.3 Unified Assay-Conditioned Decoder (`UnifiedAssayDecoder`)

Standard CellGemma Stage 2 trains 13 separate $13 \to 32 \to 32 \to 32 \to 1$ MLPs (2,619 parameters each; 34,047 total [21]). Because raw baseline dispersion and perturbation amplitudes vary by orders of magnitude across platforms, an unconditioned MLP trained on one screen breaks when moved to another.

`UnifiedAssayDecoder` replaces all 13 heads with a single 22,982-parameter (1.481× smaller) residual network (`hidden_dims = (64, 64, 64)`; **Section 4.2**, **Supplementary Note S3**). Rather than relying on assay-specific units, each gene receives 18 scale-free inputs: 10 normalized descriptors (signed direction, normalized relative rank, exponential rank decays $e^{-2r/N_{\mathrm{dir}}}$ and $e^{-5r/N_{\mathrm{dir}}}$, log-normalized rank, $\log(1+N_{\mathrm{up}})$, $\log(1+N_{\mathrm{down}})$, standardized baseline expression $x_{\mathrm{base}}/\sigma_x$ and $(x_{\mathrm{base}}-\mu_x)/\sigma_x$, and $\log(1+\max(x_{\mathrm{base}},0))$) plus an 8-dimensional task one-hot vector. A small hypernetwork (`7 → 32 → 385`) computes feature-wise linear modulation (FiLM) scales and shifts from 7 covariates measured strictly on unperturbed controls ($\log_{10} S$, $\log_{10} k_{\mathrm{pb}}$, baseline zero fraction, $\log \sigma_x$, prior-shift dispersion $\log \sigma_{\Delta}$, inverse coefficient of variation $\mu_x/\sigma_x$, and $q_{95}/\sigma_x$). Predictions scale back into assay units via $\sigma_x^{0.55}\sigma_{\Delta}^{0.45}$ and clamp at $\hat{x}_{\mathrm{post}} = \max(0, x_{\mathrm{base}} + \hat{\delta}_g)$.

### 2.4 Full-Gene Conformal Risk Control and Null Calibration

Standard pooled conformal prediction across ~20,000 genes fails on differential expression because ~19,000 nearly flat background genes pull down the global error quantile, leaving the top 100 true DEGs poorly covered. Using full ragged arrays ($G_i$ expressed genes per perturbation, without sub-sampling background genes), a minimum heteroscedastic scale `floor = 0.02` [22], 12 rank bins, and 48 clean active calibration conditions (24 Chemical, 24 Genetic; **Section 3**), we test two stratified methods:
- **Mondrian-Obs [16]:** Ranks genes at test time using a composite score $r^{\mathrm{obs}}_{i,g}$ built from predicted shift size, empirical prior $|\bar{\Delta}_g|$, and control variance $\sigma^{\mathrm{ctrl}}_{i,g}$, calibrating split-conformal quantiles within each modality-by-rank stratum.
- **Mondrian-CRC [17]:** Applies fixed a-priori monotone bin weights (`1.35` down to `0.85` across the 12 rank bins, fitting zero parameters on calibration labels) and tunes a single global risk multiplier via Theorem 1 conformal risk control over Top-100 true DEG miscoverage loss $L_i(\lambda) \in [0, 1]$ (**Table 2**, **Fig. 5a**).
- **Matched Null Calibration:** To distinguish active perturbations from true null screens, perturbation-level logit KL divergence (against uniform probabilities) is calibrated against 24 cell-line/dose-matched zero-DEG inert controls (12 A549 SciPlex 3 + 12 K562 Replogle knockdowns) and compared with cell-line Z-scores (Eq. M.15 of ref. [1]; *n* = 108 matched A549 + K562, excluding Replogle RPE1 because its essential-gene screen contains zero inert knockdowns). With 12 negative controls per modality, the smallest attainable conformal *p*-value is $p_{\min} = 1/(12+1) = 0.07692$ [23] (**Fig. 5b**, **Supplementary Table S5**).

---

## 3. Experimental Setup and Split Disjointness

1. **Training-Disjoint Evaluation Panel (200 Conditions):** Extending the PIE generalization benchmark [24], we assembled 72 calibration conditions (24 chemical active, 12 chemical inert, 24 genetic active, 12 genetic inert) and 128 test conditions: 48 chemical active (36 unseen Tahoe-100M A549 drugs [8] disjoint from SciPlex 3 plus 12 SciPlex 3 A549 reference drugs [9]), 16 chemical inert (SciPlex 3 A549), 48 genetic active (20 Replogle K562 and 20 Replogle RPE1 knockdowns unseen across K562, RPE1, HepG2, and Jurkat [11], plus 8 Norman 2-gene perturbations [12]), and 16 genetic inert (Replogle K562). Split checks confirm zero compound SMILES or target gene overlap between calibration, test, and released supervised fine-tuning (SFT) splits (`max_inert_n_sig_fdr05 = 0`, `max_inert_wilcoxon = 1.2328`).
2. **Paired 10-Rollout Baselines:** All 128 test conditions ran both Flash ablations and full 10-rollout distinct-control generation (`1,280` sequences at 1,024 max tokens; left-padding prefill match verified `max |d_logit| = 0.0000 <= 0.15`) on an 8 GB RTX 5060 GPU, evaluated via two-sided paired Wilcoxon signed-rank tests with Benjamini–Hochberg FDR control [25] and 1,000× bootstrap 95% confidence intervals.

---

## 4. Results

### 4.1 Single-Pass Logit Readout Eliminates >99.8% Latency and Restores Ranking

**Table 1** summarizes accuracy and runtime across the **84 strictly unseen zero-shot active perturbations** (holding out SciPlex 3's 12 in-corpus drugs cleanly; all 96 active test screens appear in **Fig. 2** and **Supplementary Table S1**, with full paired tests in **Supplementary Table S2**).

**Table 1 | Genome-wide ranking, correlation, and latency across strictly unseen zero-shot active perturbations (*n* = 84).**

| Method (*n* = 84 Unseen Zero-Shot) | Seq. Lat. (s) | 10-Cell Batched (s) | Speedup (Batched / Seq.) | Compute (FLOPs) | ROC-AUC [95% CI] | PR-AUC [95% CI] | Pearson Δ [95% CI] |
|---|---:|---:|---:|---:|---|---|---|
| CellGemma AR (M=10, Wilcoxon) | 946.87 | 1,209.38 | 1.0× / 1.0× | $3.08 \times 10^{14}$ | 0.448 [0.435, 0.461] | 0.249 [0.202, 0.300] | 0.300 [0.252, 0.348] |
| CellGemma AR (M=10, Mean LFC) | 946.87 | 1,209.38 | 1.0× / 1.0× | $3.08 \times 10^{14}$ | **0.664** [0.639, 0.688] | **0.397** [0.359, 0.437] | **0.300** [0.252, 0.348] |
| CellGemma AR (M=1, Mean LFC) | 94.69 | 94.69 | 12.8× / 10.0× | $3.08 \times 10^{13}$ | 0.652 [0.626, 0.677] | 0.387 [0.349, 0.427] | 0.260 [0.217, 0.302] |
| Mean-Shift Prior Baseline | 0.00 | 0.00 | N/A | 0 | 0.661 [0.637, 0.683] | 0.389 [0.350, 0.430] | 0.273 [0.226, 0.319] |
| Flash-1Pass (Target: only, β=0) | 1.44 | 1.44 | 841.5× / 658.8× | $2.13 \times 10^{13}$ | 0.547 [0.538, 0.556] | N/A | 0.241 [0.199, 0.283] |
| Flash-2Pass Softcapped (30 tanh, β=0) | 1.63 | 1.63 | 741.1× / 580.3× | $2.13 \times 10^{13}$ | 0.646 [0.621, 0.670] | N/A | 0.281 [0.239, 0.325] |
| Flash-2Pass + lstrip (500 src genes) | 0.47 | 0.47 | 2,564.1× / 2,007.5× | $4.84 \times 10^{12}$ | 0.650 [0.624, 0.675] | N/A | 0.216 [0.181, 0.250] |
| Flash-2Pass + lstrip (1,000 src genes) | **0.86** | **0.86** | **1,400.4× / 1,096.4×** | **$1.16 \times 10^{13}$** | 0.652 [0.626, 0.678] | N/A | 0.258 [0.220, 0.297] |
| **FlashCellGemma-2P (Pure β=0.0)** | 1.63 | 1.63 | 741.1× / 580.3× | $2.13 \times 10^{13}$ | **0.651** [0.625, 0.676] | **0.389** [0.352, 0.427] | **0.274** [0.235, 0.315] |
| **FlashCellGemma-2P (Blended β=0.25)** | 1.63 | 1.63 | 741.1× / 580.3× | $2.13 \times 10^{13}$ | **0.667** [0.640, 0.693] | **0.403** [0.366, 0.441] | 0.274 [0.235, 0.315] |

Three empirical findings stand out (**Supplementary Note S2**, **Supplementary Table S2**):
1. **Restoring Genome-Wide Ranking:** Across 84 unseen zero-shot perturbations, 10-rollout Wilcoxon ROC-AUC drops to **0.448** (0.386 on Tahoe, 0.444 on Norman), matching CellGemma's published broad-benchmark failure (0.493). Pure two-pass `Flash-2P` raises ROC-AUC to **0.651** ($\Delta = +0.2031, W = 32.0, p = 5.37 \times 10^{-15}, q_{\mathrm{BH}} = 1.99 \times 10^{-14}$) and lifts PR-AUC from **0.249** to **0.389** ($p = 6.64 \times 10^{-15}$). Across all 96 active test screens (**Supplementary Table S1**), pure `Flash-2P` achieves 0.655 ROC-AUC (0.669 at $\beta = 0.25$) versus 0.449 AR Wilcoxon ($p = 4.85 \times 10^{-17}$) and matches 10-rollout Mean LFC (0.655, $p = 0.672$) at **672.5×–1,275.0×** lower batched latency (1.61 s uncompacted, 0.85 s compacted vs. 1,082.72 s AR; 734.4×–1,439.9× mean per-condition speedup).
2. **Component Ablations (*n* = 84):** Conditioning Pass 2 on the `+` branch outperforms single-pass probing by **+0.1043** ROC-AUC (0.547 → 0.651, $p = 4.66 \times 10^{-15}$). Bypassing logit softcapping adds +0.0046 ($p = 1.75 \times 10^{-11}$), and stripping inter-gene spacers runs 1.89× faster (1.63 s → 0.86 s) without hurting ranking accuracy (0.652 vs. 0.651, $p = 0.180$). All tested modes retain negative Top-20 DEG $R^2$ (-1.099 vs. -0.968 AR M=10) and ~0.032–0.035 Jaccard Overlap@100 (**Fig. 2c**), confirming that single-pass probing removes ranking tie blocks rather than changing underlying zero-shot magnitude limits (Pearson Δ 0.274 beats 1-rollout AR 0.260, $p = 1.03 \times 10^{-2}$, matches Mean Shift 0.273, $p = 0.880$, and trails 10-rollout AR 0.300, $p = 9.51 \times 10^{-4}$).
3. **In-Corpus Assay Context (SciPlex 3):** On the 12 SciPlex 3 assay-reference drugs (separated because SciPlex 3 compounds appear in CellGemma SFT under an undisclosed split), `Flash-2P` reaches 0.686 ROC-AUC versus 0.589 for 10-rollout Mean LFC and 0.460 for AR Wilcoxon (**Fig. 2a**).

![Figure 2: Regime-shaded ROC-AUC comparison, Pearson Delta parity, and Overlap@N](../figures/fig2_ranking_restoration.png)

> **Figure 2 | Genome-wide ranking restoration and transcriptome parity across 5 screens (*n* = 96 total paired; 84 unseen zero-shot + 12 SciPlex 3 Assay Ref\*).** **a**, Regime-shaded ROC-AUC comparison (Chemical A549 in blue; Genetic in gray): 10-rollout Wilcoxon falls below 0.50 on Tahoe (0.386), SciPlex 3 (0.460), and Norman (0.444), whereas Flash-2P matches or exceeds 10-rollout Mean LFC across screens (0.686 vs. 0.589 on SciPlex 3). **b**, Per-dataset Pearson Δ (± s.e.m.). **c**, Jaccard Overlap@*N* across candidate DEG cutoffs.

### 4.2 Assay-Conditioned `UnifiedAssayDecoder` Transfers Across Sequencing Depths

Comparing all 13 pretrained Stage-2 decoders (**Fig. 3**) reveals why naive cross-platform transfer breaks down: baseline gene dispersion differs **11.0-fold** (0.250 SciPlex 3 to 2.743 L1000), mean baseline expression spans **59.5-fold**, and average perturbation shift differs **208-fold**, causing unconditioned transfer across assays to drop below $R^2 = -2.0$ (**Fig. 3a**).

![Figure 3: 13x13 Cross-assay transfer matrix and semi-log dispersion scaling](../figures/fig3_cross_assay_matrix.png)

> **Figure 3 | Cross-assay Stage 2 decoder failure and platform scale differences.** **a**, Centered 13 × 13 cross-decoder $R^2$ transfer matrix (centered at $R^2 = 0$, clipped at $-2.0$). **b**, Semi-log scaling of baseline expression dispersion $\sigma_{x,\mathrm{base}}$ (linear axis, 11.0-fold span from 0.250 to 2.743) against mean perturbation shift $|\bar{\Delta}_{\mathrm{global}}|$ ($\log_{10}$ axis, 208-fold span from 0.00154 to 0.319; 59.5-fold mean expression span; marker area scaled by pseudobulk aggregation $k$).

Evaluating `UnifiedAssayDecoder` (22,982 vs. 34,047 native parameters) across both teacher-decoder distillation and held-out experimental profiles (**Fig. 4**, **Supplementary Note S3**):
1. **Part A: 13-Domain Teacher Distillation (520 probe profiles; Supplementary Table S3):** Leave-one-dataset-out (LODO) training recovers positive $R^2$ on 11 of 13 domains (mean +0.406 vs. -0.181 Naive Cross-Assay, -0.093 Same-Modality, +0.225 Pooled No-Covariates), restoring SciPlex 3 (+0.877), Tahoe (+0.784), and EmeraldBay (+0.594). Singleton platforms with unique dynamic ranges (L1000 -0.962, VCC -1.678) remain difficult extrapolations, and while probe-level (*n* = 520) tests favor Unified LODO ($p = 4.13 \times 10^{-33}$ vs. Naive, $p = 7.83 \times 10^{-6}$ vs. Pooled No-Cov), domain-mean (*N* = 13) comparisons do not reach 0.05 ($p = 0.068$–$0.636$).
2. **Part B: Real Held-Out `.h5ad` Transfer (*N* = 240 conditions across 6 datasets; Supplementary Table S4):** Across actual held-out perturbation profiles, Unified LODO reaches mean $R^2_{\mathrm{DEG}} = -0.372$ (vs. Native -0.160), improving substantially over Naive Cross-Assay (-0.705, $\Delta = +0.333, q_{\mathrm{BH}} = 1.28 \times 10^{-4}$), Same-Modality Cross (-0.810, $\Delta = +0.438, q_{\mathrm{BH}} = 6.52 \times 10^{-7}$), and Pooled No-Covariates (-0.673, $\Delta = +0.301, q_{\mathrm{BH}} = 2.18 \times 10^{-4}$). When evaluated end-to-end inside `Flash-2P` (*n* = 84 unseen), Unified LPO (holding out related cell lines from the same assay family) maintains transcriptome Pearson Δ (0.268 vs. 0.274 Native; 0.309 vs. 0.277 on RPE1).

![Figure 4: Dual LODO/LPO teacher distillation and Real h5ad cross-assay transfer](../figures/fig4_lodo_hyperdecoder.png)

> **Figure 4 | Dual `UnifiedAssayDecoder` evaluation (23.0K vs. 34.0K native parameters).** **a**, Part A (*N* = 13 teacher-MLP distillation domains, aligned per assay; asterisks mark singleton platforms). **b**, Part B (*N* = 240 real held-out `.h5ad` perturbation profiles across 6 datasets).

### 4.3 Full-Gene Mondrian Conformal Risk Control and Matched Hit Discovery

**Table 2** and **Figure 5** evaluate full-gene conformal interval calibration (*n* = 96 active test conditions) and matched active-versus-inert screening (*n* = 108 matched A549 + K562, excluding 0-inert RPE1; raw *n* = 128; full stratum breakdown in **Supplementary Note S4**, **Supplementary Table S5**).

**Table 2 | Empirical full-gene conformal coverage and mean interval width across nominal confidence targets (*n* = 96 active test conditions).**

| Nominal (1 - α) | Mondrian-CRC True Top-100 | Mondrian-CRC All-Gene | Mondrian-CRC Width | Mondrian-Obs Pred Top-100 | Mondrian-Obs True Top-100 | Mondrian-Obs Width | Pooled True Top-100 | AR M=10 Gaussian Top-100 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.99 | 0.9997 | 1.0000 | 3.9249 | 0.9998 | 0.9984 | 2.3632 | 0.8277 | 0.1745 |
| 0.95 | 0.9922 | 0.9999 | 1.4398 | 0.9998 | 0.9984 | 2.3632 | 0.5212 | 0.1430 |
| **0.90** | **0.9582** | 0.9993 | 0.8058 | **0.9839** | 0.6627 | 0.3088 | 0.3594 | 0.1250 |
| 0.85 | **0.9159** | 0.9980 | 0.6368 | 0.9537 | 0.4645 | 0.2262 | 0.2772 | 0.1119 |
| 0.80 | **0.8652** | 0.9960 | 0.5338 | 0.8667 | 0.2888 | 0.1555 | 0.2179 | 0.1019 |
| 0.70 | **0.7604** | 0.9906 | 0.4242 | 0.7599 | 0.2245 | 0.1226 | 0.1373 | 0.0827 |
| 0.50 | **0.5312** | 0.9673 | 0.2944 | 0.5105 | 0.1402 | 0.0726 | 0.0571 | 0.0568 |

1. **Calibrated Full-Gene Error Bars (Table 2, Fig. 5a):** At a 90% nominal target, uncalibrated 10-rollout Gaussian intervals cover only **12.50%** of Top-100 true DEGs (width 0.0470), and standard pooled conformal calibration covers **35.94%** because ~19,000 flat background genes dominate the pooled quantile. `Mondrian-Obs` brings predicted Top-100 DEG coverage up to **98.39%** (66.27% true Top-100, width 0.3088), while `Mondrian-CRC` meets or exceeds the nominal $1 - \alpha$ target on true Top-100 DEGs at every tested level (**95.82%** at 90%, 91.59% at 85%, 86.52% at 80%, 53.12% at 50%).
2. **Modality-Divergent Hit Discovery (Fig. 5b, Supplementary Table S5):** On K562 genetic screens (*n* = 44: 28 active vs. 16 real zero-DEG inert), Flash logit concentration achieves **ROC-AUC = 0.7232** and **PR-AUC = 0.8475** (vs. 0.5357 and 0.7197 for 10-rollout Eq. M.15 Z-scores), catching 3/28 (10.71%) hits at 0.00% FPR and 0.00% empirical FDR at marginal $p \le 0.10$. On subtle A549 chemical screens, however, 10-rollout Z-scores outperform single-pass logit divergence (dose-matched SciPlex 3 *n* = 28: Flash 0.1667 vs. AR M=10 0.6667; all A549 chemical *n* = 64: 0.5391 vs. 0.9167), placing combined A549 + K562 (*n* = 108) Eq. M.15 Z at 0.6299 vs. 0.7278 (0.6583 raw Flash KL; 0.5254 raw across all 128 unmatched tests). Having only 12 inert calibration controls per modality also enforces Bates's minimum finite-sample conformal *p*-value $p_{\min} = 0.07692$ [23] (0.0 Benjamini–Hochberg power at $q = 0.10$).

![Figure 5: Mondrian-CRC calibration curves and matched-strata hit discovery ROC](../figures/fig5_conformal_calibration.png)

> **Figure 5 | Full-gene split-conformal uncertainty calibration and matched hit discovery (*n* = 108 A549 + K562, excl. 0-inert RPE1).** **a**, Empirical held-out Top-100 DEG coverage (*n* = 96 active perturbations): 10-rollout Gaussian (12.5% at 0.90) and Pooled (35.9%) severely under-cover; Mondrian-Obs covers 98.4% of predicted Top-100 DEGs (66.3% true), and Mondrian-CRC tracks above the diagonal across the full curve (95.8%). **b**, Matched-strata hit-filtering ROC curves comparing Flash against 10-rollout AR.

---

## 5. Discussion

These experiments demonstrate that CellGemma's failure on broad transcriptome-wide evaluations (0.493 ROC-AUC) reflects a decoding and evaluation bottleneck rather than an absence of ranking signal inside `google/cellgemma-e4b`. Because autoregressive rollouts stop after listing a few hundred top genes and clamp the remaining ~19,000 genes to zero, rank-based Wilcoxon tests fail on massive tie blocks. Reading two uncapped forward passes (`+` and `-`) through compacted gene prompts immediately recovers genome-wide ordering (0.651 pure / 0.667 prior-blended ROC-AUC on 84 strictly unseen perturbations; 0.655 / 0.669 across 96 active screens; **Table 1**, **Fig. 2**) while cutting latency 741×–1,400× (0.86–1.63 s vs. 946.87–1,209.38 s). Combining single-pass probing with the 23.0K-parameter `UnifiedAssayDecoder` ($\Delta R^2_{\mathrm{DEG}} = +0.301$ to $+0.438$ on real `.h5ad` transfer; **Fig. 4**) and full-gene `Mondrian-CRC` intervals (raising true Top-100 DEG coverage from 12.50% to 95.82% at 90% nominal target; **Table 2**, **Fig. 5a**) unifies fast execution, cross-assay portability, and calibrated error bars without retraining weights.

For wet-lab groups and translational bioinformatics teams, these changes turn a 20-minute cluster workload into a ~1-second screen on an ordinary 8 GB workstation GPU (**Fig. 1**). Conditioning Stage-2 decoding on baseline dispersion and library depth (**Fig. 3**) removes the need to train isolated decoder heads per platform, while replacing overconfident Monte Carlo spreads (12.50% true DEG coverage) with calibrated conformal intervals provides realistic gene-level uncertainty before committing follow-up experiments.

At the same time, direct vocabulary readout clarifies what decoding fixes versus what biological pretraining and benchmark framing still lack [7, 26, 27]. Across all 84 unseen zero-shot perturbations, the zero-compute Mean-Shift baseline already attains 0.661 ROC-AUC, 0.389 PR-AUC, and 0.273 Pearson Δ (**Table 1**), and every neural mode still shows negative Top-20 DEG $R^2$ (~ -1.0 to -1.1) and ~0.03 Jaccard overlap among Top-100 DEGs. As shown in formulation audits [7], split-specific residual priors, asymmetric loss, and QC filtering explain most fixed-split margins, making `FlashCellGemma` a natural front end for chromatin gating (`PolyChrom-Gate`) and donor-baseline calibration (`EquiCalib` [7]). Because two-pass readout scores genes in parallel without multi-token autoregressive conditioning beyond $g_1^+$, 10-rollout generation retains a modest +0.026 Pearson Δ edge (0.300 vs. 0.274, $p = 9.51 \times 10^{-4}$).

Several operational limits remain for practical deployment and future work. First, transfer onto singleton platforms with very different dynamic ranges (bulk L1000 microarrays [10] or Virtual Cell Challenge assays [15]; **Supplementary Table S3**) still yields negative $R^2$ without a few calibration examples, and all local GPU runs executed in 4-bit NF4 precision rather than `bfloat16`. Second, single-pass logit divergence separates genetic knockdowns cleanly in K562 (0.7232 ROC-AUC, 0.8475 PR-AUC) but loses sensitivity on low-amplitude chemical screens in A549 (SciPlex 3 AUC 0.1667 vs. 0.6667 for 10-rollout AR; **Supplementary Table S5**), where rollout variance captures weak dose responses better than single-pass logits. Finally, using only 12 matched inert controls per modality sets a conformal *p*-value floor at $1/13 = 0.07692$ [23], preventing Benjamini–Hochberg discoveries [25] at $q = 0.10$ and showing why future perturbation atlases should routinely include larger panels of vehicle and non-targeting negative controls.

---

## Declarations & Data Availability

- **Code & Data Availability:** The complete `FlashCellGemma` package, single-pass extractor, `UnifiedAssayDecoder`, conformal calibrators, and reproducibility scripts are publicly available under the MIT License at `https://github.com/jonugos/flash-cellgemma` (Zenodo Concept DOI `https://doi.org/10.5281/zenodo.24902490`; v1.0.0 `https://doi.org/10.5281/zenodo.24902491`). All underlying perturbation screens and pretrained weights are publicly available (CellGemma `google/cellgemma-e4b`; Tahoe-100M; SciPlex 3; Replogle Perturb-seq; Norman CRISPRa; PIE generalization splits).
- **Funding:** The author received no specific funding for this work.
- **Competing Interests:** J.R.G. reports a current role with Tandem Health and a former role with Ada Health, both outside the submitted work; neither organization had any role in the study design, data collection and analysis, decision to publish, or preparation of the manuscript.
- **Ethics Statement:** Not applicable; all analyses use publicly available, de-identified perturbation datasets and open model weights.

---

## References

1. Wang, E. et al. Predicting transcriptional responses to diverse perturbations with CellGemma. *Google DeepMind Technical Report* (2026). https://huggingface.co/google/cellgemma-e4b
2. Rizvi, S. A. et al. Scaling Large Language Models for Next-Generation Single-Cell Analysis. *bioRxiv* (2025). https://doi.org/10.1101/2025.04.14.648850
3. Theodoris, C. V. et al. Transfer learning enables predictions in network biology. *Nature* **618**, 616–624 (2023). https://doi.org/10.1038/s41586-023-06139-9
4. Cui, H. et al. scGPT: toward building a foundation model for single-cell multi-omics using generative AI. *Nature Methods* **21**, 1470–1480 (2024). https://doi.org/10.1038/s41592-024-02201-0
5. Hao, M. et al. Large-scale foundation model on single-cell transcriptomics. *Nature Methods* **21**, 1481–1491 (2024). https://doi.org/10.1038/s41592-024-02305-7
6. Bunne, C. et al. How to build the virtual cell with artificial intelligence: Priorities and opportunities. *Cell* **187**, 7045–7063 (2024). https://doi.org/10.1016/j.cell.2024.11.015
7. Rocha-Gomes, J. Benchmark Shortcuts, Literature Bias, and Clinical Confounding in Virtual-Cell Foundation Models. *Zenodo* (2026). https://doi.org/10.5281/zenodo.24902487
8. Zhang, J. et al. Tahoe-100M: A Giga-Scale Single-Cell Perturbation Atlas for Context-Dependent Gene Function and Cellular Modeling. *bioRxiv* (2025). https://doi.org/10.1101/2025.02.20.639398
9. Srivatsan, S. R. et al. Massively multiplex chemical transcriptomics at single-cell resolution. *Science* **367**, 45–51 (2020). https://doi.org/10.1126/science.aax6234
10. Subramanian, A. et al. A Next Generation Connectivity Map: L1000 Platform and the First 1,000,000 Profiles. *Cell* **171**, 1437–1452.e17 (2017). https://doi.org/10.1016/j.cell.2017.10.049
11. Replogle, J. M. et al. Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq. *Cell* **185**, 2559–2575 (2022). https://doi.org/10.1016/j.cell.2022.05.013
12. Norman, T. M. et al. Exploring genetic interaction manifolds constructed from rich single-cell phenotypes. *Science* **365**, 786–793 (2019). https://doi.org/10.1126/science.aax4438
13. Dong, M. et al. Causal identification of single-cell experimental perturbation effects with CINEMA-OT. *Nature Methods* **20**, 1769–1779 (2023). https://doi.org/10.1038/s41592-023-02040-5
14. Han, Y. et al. TISCH2: expanded datasets and new tools for single-cell transcriptome analyses of the tumor microenvironment. *Nucleic Acids Research* **51**, D1425–D1431 (2023). https://doi.org/10.1093/nar/gkac959
15. Roohani, Y. H. et al. Virtual Cell Challenge: Toward a Turing test for the virtual cell. *Cell* **188**, 3370–3374 (2025). https://doi.org/10.1016/j.cell.2025.06.008
16. Vovk, V., Gammerman, A. & Shafer, G. *Algorithmic Learning in a Random World*. Springer (2005). https://doi.org/10.1007/b106715
17. Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L. & Schuster, T. Conformal Risk Control. *International Conference on Learning Representations (ICLR)* (2024). https://doi.org/10.48550/arXiv.2208.02814
18. Dettmers, T., Pagnoni, A., Holtzman, A. & Zettlemoyer, L. QLoRA: Efficient finetuning of quantized LLMs. *Advances in Neural Information Processing Systems (NeurIPS)* **36**, 10088–10115 (2023). https://doi.org/10.48550/arXiv.2305.14314
19. Kudo, T. & Richardson, J. SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. *Proceedings of EMNLP: System Demonstrations*, 66–71 (2018). https://doi.org/10.18653/v1/D18-2012
20. Plackett, R. L. The analysis of permutations. *Journal of the Royal Statistical Society: Series C (Applied Statistics)* **24**, 193–202 (1975). https://doi.org/10.2307/2346567
21. Lotfollahi, M. et al. Predicting cellular responses to complex perturbations in high-throughput screens. *Molecular Systems Biology* **19**, e11517 (2023). https://doi.org/10.15252/msb.202211517
22. Romano, Y., Patterson, E. & Candès, E. Conformalized quantile regression. *Advances in Neural Information Processing Systems (NeurIPS)* **32**, 3543–3553 (2019). https://doi.org/10.48550/arXiv.1905.03222
23. Bates, S., Candès, E., Lei, L., Romano, Y. & Sesia, M. Testing for outliers with conformal p-values. *The Annals of Statistics* **51**, 149–178 (2023). https://doi.org/10.1214/22-AOS2244
24. Verma, R. et al. PIE: Generalizing perturbation effects across unseen perturbations, contexts and datasets. *bioRxiv* (2026). https://doi.org/10.64898/2026.10.02.756297
25. Benjamini, Y. & Hochberg, Y. Controlling the false discovery rate: a practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B* **57**, 289–300 (1995). https://doi.org/10.1111/j.2517-6161.1995.tb02031.x
26. Ahlmann-Eltze, C., Huber, W. & Anders, S. Deep-learning-based gene perturbation effect prediction does not yet outperform simple linear baselines. *Nature Methods* **22**, 1657–1661 (2025). https://doi.org/10.1038/s41592-025-02772-6
27. Kedzierska, K. Z., Crawford, L., Amini, A. P. & Lu, A. X. Zero-shot evaluation reveals limitations of single-cell foundation models. *Genome Biology* **26**, 101 (2025). https://doi.org/10.1186/s13059-025-03574-x
