"""Compile human-readable master statistical tables (H1, H2, H3) from verified Paper 2 benchmark outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT
RESULTS_DIR = PAPER_DIR / "results"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fmt_ci(d: dict[str, float], digits: int = 3) -> str:
    return f"{d['mean']:.{digits}f} [{d['ci_low']:.{digits}f}, {d['ci_high']:.{digits}f}]"


def _boot(vals: list[float], n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    b = arr[idx].mean(axis=1)
    return {
        "mean": float(arr.mean()),
        "sem": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
        "ci_low": float(np.quantile(b, 0.025)),
        "ci_high": float(np.quantile(b, 0.975)),
        "n": int(len(arr)),
    }


def main() -> None:
    gpu_sum = json.loads((RESULTS_DIR / "gpu_benchmark_summary.json").read_text(encoding="utf-8"))
    per_cond = _read_csv(RESULTS_DIR / "gpu_per_condition_metrics.csv")
    manifest = json.loads((RESULTS_DIR / "eval_split_manifest.json").read_text(encoding="utf-8"))
    lodo_sum = json.loads((RESULTS_DIR / "lodo_summary_metrics.json").read_text(encoding="utf-8"))
    lodo_rows = _read_csv(RESULTS_DIR / "lodo_cross_assay_summary.csv")
    lodo_tests = json.loads((RESULTS_DIR / "lodo_statistical_tests.json").read_text(encoding="utf-8"))
    cov_rows = _read_csv(RESULTS_DIR / "conformal_coverage_curve.csv")
    hit_eval = json.loads((RESULTS_DIR / "conformal_hit_separation.json").read_text(encoding="utf-8"))

    paired_act = [r for r in per_cond if int(r.get("has_ar", 0)) == 1 and int(r["is_active"]) == 1]
    unseen_act = [r for r in paired_act if r.get("holdout_tier") != "sciplex3_in_corpus_assay_ref"]
    all_test = [r for r in per_cond if r["split"] == "test"]

    lines: list[str] = []
    lines.append("# Master Statistical Benchmark Tables, Paper 2 (`FlashCellGemma`)\n")
    lines.append(
        f"- **Hardware:** `{gpu_sum['hardware']['gpu_name']}` "
        f"(Base VRAM: `{gpu_sum['hardware']['allocated_vram_gib']:.2f} GiB`, "
        f"Peak VRAM: `{gpu_sum['hardware']['peak_vram_gib']:.2f} GiB`)\n"
    )
    lines.append(
        f"- **Evaluation Splits:** `{manifest['total_conditions']}` curated experimental conditions "
        f"(`72` calibration + `{len(all_test)}` paired test: `{len(unseen_act)}` verified unseen zero-shot active + "
        f"`{len(paired_act) - len(unseen_act)}` `SciPlex 3` in-corpus assay reference active + "
        f"`{len(all_test) - len(paired_act)}` cell-line/dose-matched 0-DEG inert; all `{len(all_test)}` test conditions "
        f"paired across `M = 10` distinct-control-cell AR rollouts at `max_new_tokens = 1024` = `{len(all_test) * 10}` rollouts).\n"
    )
    la = manifest["leakage_audit"]
    lines.append(
        f"- **Split Disjointness & Negative-Control Audit:** `smiles_sft_train_leak={la['smiles_sft_train_leak']}`, "
        f"`tahoe_sciplex_overlap={la.get('tahoe_sciplex_overlap', 0)}`, "
        f"`hgnc_sft_train_leak={la['hgnc_sft_train_leak']}`, "
        f"`smiles_cal_test_intersection={la['smiles_cal_test_intersection']}`, "
        f"`hgnc_cal_test_intersection={la['hgnc_cal_test_intersection']}`, "
        f"`norman_gene_cal_test_intersection={la['norman_gene_cal_test_intersection']}`, "
        f"`max_inert_n_sig_fdr05={la['max_inert_n_sig_fdr05']}`, "
        f"`max_inert_wilcoxon={la['max_inert_wilcoxon']:.4f}`.\n"
    )

    def _append_t1_table(title_str: str, sub_rows: list[dict[str, str]]) -> None:
        lines.append(f"## {title_str}\n")
        lines.append("| Method | Seq. Latency (s) | 10-Cell Batched (s) | Shared-KV Latency (s) | Speedup vs AR M=10 (Shared-KV / 10-Cell / Seq) | Total FLOPs / Cond. | ROC-AUC [95% CI] | PR-AUC [95% CI] | Pearson Δ [95% CI] | DEG R² (k=20) | Overlap@100 | Dir. Match |")
        lines.append("|---|---:|---:|---:|---:|---:|---|---|---|---:|---:|---:|")

        t1_specs = [
            ("CellGemma AR (M=10, Wilcoxon vs real ctrl)", "ar_m10_seq_sec", "ar_m10_10cell_sec", "ar_m10_shared_kv_sec", "ar_m10_flops", "ar_m10_roc_auc_wilcox", "ar_m10_pr_auc_wilcox", "ar_m10_pearson_delta", "ar_m10_deg_r2_20", "ar_m10_overlap_100", "ar_m10_dir_match"),
            ("CellGemma AR (M=10, |LFC| rank)", "ar_m10_seq_sec", "ar_m10_10cell_sec", "ar_m10_shared_kv_sec", "ar_m10_flops", "ar_m10_roc_auc_lfc", "ar_m10_pr_auc_lfc", "ar_m10_pearson_delta", "ar_m10_deg_r2_20", "ar_m10_overlap_100", "ar_m10_dir_match"),
            ("CellGemma AR (M=3, |LFC|)", "ar_m3_sec", "ar_m3_sec", "ar_m3_sec", "ar_m3_flops", "ar_m3_roc_auc", "ar_m3_pr_auc", "ar_m3_pearson_delta", "ar_m3_deg_r2_20", None, None),
            ("CellGemma AR (M=1, |LFC|)", "ar_m1_sec", "ar_m1_sec", "ar_m1_sec", "ar_m1_flops", "ar_m1_roc_auc", "ar_m1_pr_auc", "ar_m1_pearson_delta", "ar_m1_deg_r2_20", None, None),
            ("Mean-Shift Prior Baseline", None, None, None, None, "ms_roc_auc", "ms_pr_auc", "ms_pearson_delta", None, None, None),
            ("Flash-1Pass (Target: Prefix, blend=0.0)", "flash_1p_sec", "flash_1p_sec", "flash_1p_sec", "flash_1p_flops", "flash_1p_roc_auc", None, "flash_1p_pearson_delta", None, None, None),
            ("Flash-2Pass Softcapped (30·tanh, blend=0.0)", "flash_2p_sec", "flash_2p_sec", "flash_2p_sec", "flash_2p_flops", "flash_cap_roc_auc", None, "flash_cap_pearson_delta", None, None, None),
            ("Flash-2Pass + lstrip (K_src=250)", "flash_k250_sec", "flash_k250_sec", "flash_k250_sec", "flash_k250_flops", "flash_k250_roc_auc", None, "flash_k250_pearson_delta", None, None, None),
            ("Flash-2Pass + lstrip (K_src=500)", "flash_k500_sec", "flash_k500_sec", "flash_k500_sec", "flash_k500_flops", "flash_k500_roc_auc", None, "flash_k500_pearson_delta", None, None, None),
            ("Flash-2Pass + lstrip (K_src=1000, blend=0.0)", "flash_2p_lstrip_sec", "flash_2p_lstrip_sec", "flash_2p_lstrip_sec", "flash_2p_lstrip_flops", "flash_2p_lstrip_roc_auc", None, "flash_2p_lstrip_pearson_delta", None, None, None),
            ("FlashCellGemma-2P (Pure Logits blend=0.0)", "flash_2p_sec", "flash_2p_sec", "flash_2p_sec", "flash_2p_flops", "flash_2p_roc_auc", "flash_2p_pr_auc", "flash_2p_pearson_delta", "flash_2p_deg_r2_20", "flash_2p_overlap_100", "flash_2p_dir_match"),
            ("FlashCellGemma-2P (Prior-Blended blend=0.25)", "flash_2p_sec", "flash_2p_sec", "flash_2p_sec", "flash_2p_flops", "flash_2p_blend25_roc_auc", "flash_2p_blend25_pr_auc", "flash_2p_pearson_delta", "flash_2p_deg_r2_20", "flash_2p_overlap_100", "flash_2p_dir_match"),
            ("FlashCellGemma-2P + Zero-Shot LPO Unified", "flash_2p_sec", "flash_2p_sec", "flash_2p_sec", "flash_2p_flops", "flash_uni_lpo_roc_auc", None, "flash_uni_lpo_pearson_delta", "flash_uni_lpo_deg_r2_20", None, None),
        ]

        m10_seq_mean = float(np.mean([float(r["ar_m10_seq_sec"]) for r in sub_rows]))
        m10_10c_mean = float(np.mean([float(r["ar_m10_10cell_sec"]) for r in sub_rows]))
        m10_kv_mean = float(np.mean([float(r["ar_m10_shared_kv_sec"]) for r in sub_rows]))
        for label, f_seq, f_10c, f_kv, f_fl, f_roc, f_pr, f_pd, f_r2, f_ov, f_dm in t1_specs:
            seq_str = f"{np.mean([float(r[f_seq]) for r in sub_rows]):.2f}" if f_seq else "0.00"
            c10_str = f"{np.mean([float(r[f_10c]) for r in sub_rows]):.2f}" if f_10c else "0.00"
            kv_str = f"{np.mean([float(r[f_kv]) for r in sub_rows]):.2f}" if f_kv else "0.00"
            if f_kv:
                spd_str = (
                    f"{m10_kv_mean / np.mean([float(r[f_kv]) for r in sub_rows]):.1f}x / "
                    f"{m10_10c_mean / np.mean([float(r[f_10c]) for r in sub_rows]):.1f}x / "
                    f"{m10_seq_mean / np.mean([float(r[f_seq]) for r in sub_rows]):.1f}x"
                )
            else:
                spd_str = "N/A"
            fl_str = f"{np.mean([float(r[f_fl]) for r in sub_rows]):.2e}" if f_fl else "0"
            roc_str = _fmt_ci(_boot([float(r[f_roc]) for r in sub_rows])) if f_roc else "N/A"
            pr_str = _fmt_ci(_boot([float(r[f_pr]) for r in sub_rows])) if f_pr else "N/A"
            pd_str = _fmt_ci(_boot([float(r[f_pd]) for r in sub_rows])) if f_pd else "N/A"
            r2_str = f"{np.mean([float(r[f_r2]) for r in sub_rows]):.3f}" if f_r2 else "N/A"
            ov_str = f"{np.mean([float(r[f_ov]) for r in sub_rows]):.3f}" if f_ov else "N/A"
            dm_str = f"{np.mean([float(r[f_dm]) for r in sub_rows]):.3f}" if f_dm else "N/A"
            lines.append(f"| {label} | {seq_str} | {c10_str} | {kv_str} | {spd_str} | {fl_str} | {roc_str} | {pr_str} | {pd_str} | {r2_str} | {ov_str} | {dm_str} |")
        lines.append("")

    _append_t1_table(f"Table 1A (Primary Headline). Verified Unseen Zero-Shot Perturbations (n = {len(unseen_act)}, excl. SciPlex 3)", unseen_act)
    _append_t1_table(f"Table 1B. All Five Paired Active Screens (n = {len(paired_act)}, incl. SciPlex 3 In-Corpus Assay Reference)", paired_act)

    lines.append("\n### Per-Dataset Stratified Breakdown (`Tahoe A549`, `SciPlex 3 In-Corpus Assay Ref`, `Replogle K562`, `Replogle RPE1`, `Norman 2-Gene`)\n")
    lines.append("| Dataset | Holdout Tier | n | AR M=10 ROC-AUC (Wilcox) | AR M=10 ROC-AUC (|LFC|) | Flash-2P ROC-AUC (blend=0.0) | Flash-2P ROC-AUC (blend=0.25) | AR M=10 PR-AUC (Wilcox) | Flash-2P PR-AUC | AR M=10 Pearson Δ | Flash-2P Pearson Δ | Flash+LPO Pearson Δ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    tier_desc = {
        "tahoe": "Unseen PIE Drug (45 lines)",
        "sciplex": "In-Corpus Assay Ref (Unreleased SFT Split)",
        "k562": "Unseen 4-Line Knockdown",
        "rpe1": "Unseen 4-Line Knockdown",
        "norman": "2-Gene Unseen/One-Seen",
    }
    for ds_name in ["tahoe", "sciplex", "k562", "rpe1", "norman"]:
        sub = [r for r in paired_act if r["dataset"] == ds_name]
        lines.append(
            f"| `{ds_name}` | {tier_desc[ds_name]} | {len(sub)} | "
            f"{np.mean([float(r['ar_m10_roc_auc_wilcox']) for r in sub]):.3f} | "
            f"{np.mean([float(r['ar_m10_roc_auc_lfc']) for r in sub]):.3f} | "
            f"{np.mean([float(r['flash_2p_roc_auc']) for r in sub]):.3f} | "
            f"{np.mean([float(r['flash_2p_blend25_roc_auc']) for r in sub]):.3f} | "
            f"{np.mean([float(r['ar_m10_pr_auc_wilcox']) for r in sub]):.3f} | "
            f"{np.mean([float(r['flash_2p_pr_auc']) for r in sub]):.3f} | "
            f"{np.mean([float(r['ar_m10_pearson_delta']) for r in sub]):.3f} | "
            f"{np.mean([float(r['flash_2p_pearson_delta']) for r in sub]):.3f} | "
            f"{np.mean([float(r['flash_uni_lpo_pearson_delta']) for r in sub]):.3f} |"
        )

    lines.append(f"\n### Paired Non-Parametric Wilcoxon Signed-Rank Tests on Primary Unseen Panel (n = {len(unseen_act)}, BH FDR Corrected)\n")
    lines.append("| Comparison | n | Mean A | Mean B | Mean Diff | Median Diff | Wilcoxon W | p-value | BH q-value |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for w in gpu_sum["unseen_zs_wilcoxon_bh_tests"]:
        lines.append(
            f"| {w['comparison']} | {w['n_pairs']} | {w['mean_a']:.4f} | {w['mean_b']:.4f} | "
            f"{w['mean_diff']:+.4f} | {w['median_diff']:+.4f} | {w['wilcoxon_stat']:.1f} | "
            f"{w['p_value']:.3e} | {w['q_value_bh']:.3e} |"
        )

    # Table 2A & 2B: Teacher-MLP Distillation vs Real .h5ad Cross-Assay Reconstruction
    arch = lodo_sum["architecture"]
    lines.append(
        f"\n## Table 2A. Teacher-Decoder Functional Distillation Across 13 Domains "
        f"(`UnifiedAssayDecoder` = `{arch['unified_decoder_trainable_params']:,}` params vs. `13 × {arch['native_decoder_params_each']:,} = {arch['native_decoder_params_total_13']:,}` native params)\n"
    )
    lines.append("| Held-Out Assay | Modality | Singleton Platform | Naive Cross R² | Same-Mod R² | Pooled No-Cov R² | Unified LODO R² [95% CI] | Unified LPO R² | LODO Pearson r |")
    lines.append("|---|---|---:|---:|---:|---:|---|---:|---:|")
    for r in lodo_rows:
        lines.append(
            f"| `{r['held_out_assay']}` | {r['modality']} | {r['is_singleton_platform']} | "
            f"{float(r['naive_cross_assay_r2']):+.3f} | {float(r['same_modality_cross_r2']):+.3f} | "
            f"{float(r['pooled_no_covariates_r2']):+.3f} | "
            f"{float(r['unified_lodo_r2']):+.3f} [{float(r['unified_lodo_ci_low']):+.3f}, {float(r['unified_lodo_ci_high']):+.3f}] | "
            f"{float(r['unified_lpo_r2']):+.3f} | {float(r['unified_lodo_pearson_r']):.3f} |"
        )

    pb = lodo_sum["part_b_real_h5ad_reconstruction"]
    lines.append(f"\n## Table 2B. Real Held-Out Post-Perturbation `.h5ad` Cross-Assay Reconstruction (`{pb['n_conditions_total']}` Real Conditions Across `{pb['n_datasets']}` Datasets)\n")
    lines.append("| Dataset | Modality | n | Native R²_DEG | Unified LODO R²_DEG | Unified LPO R²_DEG | Same-Mod R²_DEG | Naive Cross R²_DEG | Pooled No-Cov R²_DEG | Native Top100 R² | LODO Top100 R² | Native Pearson Δ | LODO Pearson Δ |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for d in pb["per_dataset"]:
        lines.append(
            f"| `{d['dataset']}` | {d['modality']} | {d['n_conditions']} | {d['native_r2_deg']:+.3f} | "
            f"{d['unified_lodo_r2_deg']:+.3f} | {d['unified_lpo_r2_deg']:+.3f} | {d['same_modality_r2_deg']:+.3f} | "
            f"{d['naive_cross_r2_deg']:+.3f} | {d['pooled_nocov_r2_deg']:+.3f} | {d['native_r2_top100']:+.3f} | "
            f"{d['unified_lodo_r2_top100']:+.3f} | {d['native_pearson_delta']:.3f} | {d['unified_lodo_pearson_delta']:.3f} |"
        )

    lines.append("\n**Dual LODO Wilcoxon Signed-Rank Tests:**\n")
    for lt in lodo_tests:
        lines.append(f"- `{lt['comparison']}`: ΔR² = `{lt['mean_diff']:+.4f}`, $p = {lt['p_value']:.3e}$, $q_{{\\mathrm{{BH}}}} = {lt['q_value_bh']:.3e}$.")

    # Table 3: Mondrian-CRC & Mondrian-Obs vs Pooled Split Conformal + De-Confounded Hit Separation
    lines.append("\n## Table 3. Mondrian-CRC & Observable-Stratified Split-Conformal Coverage vs. Pooled / Gaussian + De-Confounded Hit Separation\n")
    lines.append("| Nominal (1 - α) | Mondrian-CRC Top-100 DEG | Mondrian-CRC All-Gene | Mondrian-CRC Width | Mondrian-Obs Pred-Top-100 | Mondrian-Obs True-Top-100 | Mondrian-Obs Width | Pooled Top-100 DEG | AR M=10 Top-100 DEG |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c in cov_rows:
        lines.append(
            f"| {float(c['nominal_coverage']):.2f} | {float(c['mondrian_crc_top100_deg_coverage']):.4f} | "
            f"{float(c['mondrian_crc_empirical_coverage']):.4f} | {float(c['mondrian_crc_mean_width']):.4f} | "
            f"{float(c['mondrian_obs_pred_top100_coverage']):.4f} | {float(c['mondrian_obs_top100_deg_coverage']):.4f} | "
            f"{float(c['mondrian_obs_mean_width']):.4f} | {float(c['pooled_top100_deg_coverage']):.4f} | "
            f"{float(c['m10_gaussian_top100_deg_coverage']):.4f} |"
        )

    lines.append("\n**De-Confounded Active-vs-Inert Hit Discovery Across Matched Strata:**\n")
    ov = hit_eval["overall"]
    ov_raw = hit_eval["overall_raw_all_128"]
    k562_st = hit_eval["matched_k562_genetic"]
    lines.append(
        f"- **Stratified Conformal Null Power & Empirical FDR (`Bates et al., 2023` finite-sample bound):** "
        f"With $n_{{\\text{{null}}}} = 12$ inerts per modality ($p_{{\\min}} = 1/(12+1) = {ov['min_conformal_pvalue_per_modality']:.4f}$), "
        f"multiplicity-adjusted BH power at $q = 0.10$ is `{ov_raw['conformal_bh_q10_power']:.4f}` (`p_min` algebraic bound), "
        f"whereas marginal conformal selection ($p \\le 0.10$) on `matched_k562_genetic` achieves power = `{k562_st['k562_marginal_p10_power']:.4f}` (`{k562_st['k562_marginal_p10_discoveries']}/28` hits), "
        f"FPR = `{k562_st['k562_marginal_p10_empirical_fpr']:.4f}`, empirical FDR = `{k562_st['k562_marginal_p10_empirical_fdr']:.4f}` "
        f"(vs. matched all-A549+K562 marginal power = `{ov['matched_marginal_p10_power']:.4f}` at FDR = `{ov['matched_marginal_p10_empirical_fdr']:.4f}`, "
        f"and heuristic `AR Z > 1.96` empirical FDR = `{ov['ar_z196_empirical_fdr']:.4f}`)."
    )
    lines.append(
        f"- **All {ov_raw['n_test_conditions']} Test Conditions Raw KL (`RPE1` excluded from `Eq. M.15 Z` due to `0` inert controls):** "
        f"Flash `kl_unif` ROC-AUC=`{ov_raw['flash_kl_roc_auc']:.4f}`, PR-AUC=`{ov_raw['flash_kl_pr_auc']:.4f}`, "
        f"Stratified Conformal ROC-AUC=`{ov_raw['flash_stratified_conformal_roc_auc']:.4f}`, AR `t-stat` ROC-AUC=`{ov_raw['ar_raw_tstat_roc_auc']:.4f}`."
    )
    for s_key, s_label in [
        ("overall", "Matched A549+K562 Conditions (76 Active vs. 32 Inert, excl. 0-inert RPE1)"),
        ("matched_sciplex_a549_dose", "SciPlex 3 A549 Dose-Matched (12 Active vs. 16 Inert)"),
        ("matched_all_a549_chemical", "All A549 Chemical (48 Active vs. 16 Inert)"),
        ("matched_k562_genetic", "K562 Genetic (28 Active vs. 16 Real 0-DEG Inert)"),
    ]:
        st = hit_eval[s_key]
        lines.append(
            f"- **{s_label}:** Flash `kl_unif` ROC-AUC=`{st['flash_kl_roc_auc']:.4f}`, M.15 Z ROC-AUC=`{st['flash_m15_z_roc_auc']:.4f}`, "
            f"PR-AUC=`{st['flash_kl_pr_auc']:.4f}` vs. AR M=10 `Eq. M.15` Z ROC-AUC=`{st['ar_m15_z_roc_auc']:.4f}`, "
            f"PR-AUC=`{st['ar_m15_z_pr_auc']:.4f}`."
        )

    out_path = RESULTS_DIR / "master_statistical_tables.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
