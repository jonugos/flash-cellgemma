"""Evaluation metrics and non-parametric statistical tests matching CellGemma Section M.3.3."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


def pearson_delta(pred_delta: np.ndarray, true_delta: np.ndarray) -> float:
    """Pearson correlation r_delta across all G measured genes (Section M.3.3.2)."""
    if np.std(pred_delta) < 1e-12 or np.std(true_delta) < 1e-12:
        return 0.0
    r = float(np.corrcoef(pred_delta, true_delta)[0, 1])
    return 0.0 if np.isnan(r) else r


def deg_r2(pred_expr: np.ndarray, true_expr: np.ndarray, top_k_indices: np.ndarray) -> float:
    """Coefficient of determination R^2 over ground-truth top-K DEGs (Section M.3.3.1)."""
    y_true = true_expr[top_k_indices]
    y_pred = pred_expr[top_k_indices]
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot < 1e-12:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def overlap_jaccard_at_n(pred_scores: np.ndarray, sig_mask: np.ndarray, n: int) -> float:
    """Jaccard Overlap@N between top-N predicted candidates and true significant DEGs (Section M.3.3.2)."""
    top_n_idx = np.argsort(pred_scores)[::-1][:n]
    pred_mask = np.zeros_like(sig_mask, dtype=bool)
    pred_mask[top_n_idx] = True
    inter = int(np.logical_and(pred_mask, sig_mask).sum())
    union = int(np.logical_or(pred_mask, sig_mask).sum())
    if union == 0:
        return 0.0
    return float(inter / union)


def wilcoxon_fdr_scores(pred_cells: np.ndarray, ctrl_cells: np.ndarray) -> np.ndarray:
    """Compute cell-eval continuous ranking score s_g = -log10(max(FDR_pred, 1e-10)) across cells.

    Vectorized normal-approximation Mann-Whitney U / Wilcoxon rank-sum test with tie correction
    across G genes for fast exact genome-wide evaluation.
    """
    n1 = pred_cells.shape[0]
    n2 = ctrl_cells.shape[0]
    n_tot = n1 + n2
    combined = np.vstack([pred_cells, ctrl_cells])  # (n1 + n2, G)
    G = combined.shape[1]
    pvals = np.ones(G, dtype=np.float64)

    # Rank each column with average tie handling via scipy.stats.rankdata
    ranks = stats.rankdata(combined, axis=0, method="average")
    r1 = ranks[:n1].sum(axis=0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu_u = n1 * n2 / 2.0

    # Tie correction: check constant columns first
    ptp = combined.max(axis=0) - combined.min(axis=0)
    active = ptp > 1e-12
    if np.any(active):
        # Exact tie variance adjustment on active columns
        act_idx = np.where(active)[0]
        for idx in act_idx:
            col = combined[:, idx]
            _, counts = np.unique(col, return_counts=True)
            tie_term = np.sum(counts**3 - counts) / (n_tot * (n_tot - 1))
            var_u = (n1 * n2 / 12.0) * ((n_tot + 1) - tie_term)
            if var_u > 1e-12:
                z = (abs(u1[idx] - mu_u) - 0.5) / np.sqrt(var_u)
                z = max(0.0, z)
                pvals[idx] = 2.0 * stats.norm.sf(z)

    # Benjamini-Hochberg FDR adjustment
    order = np.argsort(pvals)
    ranked_p = pvals[order]
    fdr_sorted = np.minimum.accumulate((ranked_p * G / np.arange(1, G + 1))[::-1])[::-1]
    fdr = np.empty_like(pvals)
    fdr[order] = np.clip(fdr_sorted, 1e-10, 1.0)
    return -np.log10(fdr)


def compute_perturbation_metrics(
    pred_expr: np.ndarray,
    ctrl_expr: np.ndarray,
    true_expr: np.ndarray,
    sig_mask: np.ndarray,
    true_abs_stat: np.ndarray | None = None,
    continuous_rank_score: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute full suite of magnitude, direction, and threshold-free genome-wide ranking metrics."""
    pred_delta = pred_expr - ctrl_expr
    true_delta = true_expr - ctrl_expr

    if true_abs_stat is None:
        true_abs_stat = np.abs(true_delta)

    top20 = np.argsort(true_abs_stat)[::-1][:20]
    top100 = np.argsort(true_abs_stat)[::-1][:100]

    rank_score = continuous_rank_score if continuous_rank_score is not None else np.abs(pred_delta)

    n_sig = int(sig_mask.sum())
    n_genes = len(sig_mask)
    if 0 < n_sig < n_genes:
        roc = float(roc_auc_score(sig_mask.astype(np.int32), rank_score))
        pr = float(average_precision_score(sig_mask.astype(np.int32), rank_score))
    else:
        roc = float("nan")
        pr = float("nan")

    if n_sig >= 3:
        rho_res = stats.spearmanr(pred_delta[sig_mask], true_delta[sig_mask])
        spearman_lfc = 0.0 if np.isnan(rho_res.statistic) else float(rho_res.statistic)
        dir_match = float(np.mean(np.sign(pred_delta[sig_mask]) == np.sign(true_delta[sig_mask])))
    else:
        spearman_lfc = float("nan")
        dir_match = float("nan")

    return {
        "pearson_delta": pearson_delta(pred_delta, true_delta),
        "deg_r2_20": deg_r2(pred_expr, true_expr, top20),
        "deg_r2_100": deg_r2(pred_expr, true_expr, top100),
        "de_spearman_lfc": spearman_lfc,
        "direction_match": dir_match,
        "roc_auc": roc,
        "pr_auc": pr,
        "overlap_50": overlap_jaccard_at_n(rank_score, sig_mask, 50),
        "overlap_100": overlap_jaccard_at_n(rank_score, sig_mask, 100),
        "overlap_200": overlap_jaccard_at_n(rank_score, sig_mask, 200),
        "overlap_500": overlap_jaccard_at_n(rank_score, sig_mask, 500),
    }


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean, SEM, and percentile bootstrap 95% CI (1,000x default)."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": float("nan"), "sem": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    return {
        "mean": float(arr.mean()),
        "sem": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
        "ci_low": float(np.quantile(boot_means, alpha)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha)),
        "n": int(len(arr)),
    }


def paired_wilcoxon_bh(
    comparisons: list[tuple[str, np.ndarray, np.ndarray]],
    alternative: str = "two-sided",
) -> list[dict[str, Any]]:
    """Run paired Wilcoxon signed-rank tests with Benjamini-Hochberg FDR correction."""
    raw_results = []
    pvals = []
    for name, x, y in comparisons:
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        valid = ~(np.isnan(x_arr) | np.isnan(y_arr))
        diff = x_arr[valid] - y_arr[valid]
        nonzero = np.abs(diff) > 1e-12
        if int(nonzero.sum()) >= 6:
            res = stats.wilcoxon(diff[nonzero], alternative=alternative)
            stat_val, p_val = float(res.statistic), float(res.pvalue)
        else:
            stat_val, p_val = float("nan"), 1.0
        pvals.append(p_val)
        raw_results.append({
            "comparison": name,
            "n_pairs": int(valid.sum()),
            "mean_a": float(x_arr[valid].mean()) if valid.any() else float("nan"),
            "mean_b": float(y_arr[valid].mean()) if valid.any() else float("nan"),
            "mean_diff": float(diff.mean()) if len(diff) else float("nan"),
            "median_diff": float(np.median(diff)) if len(diff) else float("nan"),
            "wilcoxon_stat": stat_val,
            "p_value": p_val,
        })

    m = len(pvals)
    if m > 0:
        p_arr = np.asarray(pvals, dtype=np.float64)
        order = np.argsort(p_arr)
        q_sorted = np.minimum.accumulate((p_arr[order] * m / np.arange(1, m + 1))[::-1])[::-1]
        q_vals = np.empty_like(p_arr)
        q_vals[order] = np.clip(q_sorted, 0.0, 1.0)
        for r, q in zip(raw_results, q_vals):
            r["q_value_bh"] = float(q)
    return raw_results
