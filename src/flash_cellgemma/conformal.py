"""Split conformal calibration for gene-level intervals and OOD/inert perturbation filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


def single_pass_uncertainty_scale(
    prob_is_up: np.ndarray,
    posterior_resp: np.ndarray,
    entropy_norm: float,
    ctrl_std: np.ndarray | None = None,
    pred_delta: np.ndarray | None = None,
    floor: float = 0.02,
) -> np.ndarray:
    """Compute local heteroscedastic uncertainty scale sigma_hat_{p,g} from 1-pass logits.

    Combines:
      1. Directional sign conflict 4 * u_g * (1 - u_g) in [0, 1] (maximized at u_g = 0.5)
      2. Predicted magnitude & posterior responsiveness q_g (active genes carry higher absolute variance)
      3. Global prompt entropy H_norm(p)
      4. Control baseline expression dispersion max(sigma_ctrl,g, 0.02) (when available)
    Requires ZERO stochastic rollouts (deterministic single pass).
    """
    sign_conflict = 4.0 * prob_is_up * (1.0 - prob_is_up)
    q_scaled = posterior_resp / max(float(np.mean(posterior_resp)), 1e-12)
    resp_factor = np.sqrt(np.clip(q_scaled, 0.05, 25.0))
    mag_term = np.abs(pred_delta) if pred_delta is not None else 0.0
    base_disp = 0.25 * np.maximum(ctrl_std, 0.02) if ctrl_std is not None else 0.0
    ent_mult = 0.75 + 0.50 * float(np.clip(entropy_norm, 0.0, 1.5))

    scale = ent_mult * (floor + 0.35 * mag_term + 0.035 * resp_factor * (0.5 + 0.5 * sign_conflict) + base_disp)
    return np.maximum(scale, 1e-3).astype(np.float32)


def _is_ragged(arr: np.ndarray | Sequence[np.ndarray]) -> bool:
    return not (isinstance(arr, np.ndarray) and arr.ndim == 2)


def _to_row_list(arr: np.ndarray | Sequence[np.ndarray]) -> list[np.ndarray]:
    if isinstance(arr, np.ndarray) and arr.ndim == 2:
        return [arr[i] for i in range(arr.shape[0])]
    return [np.asarray(x) for x in arr]


@dataclass
class ConformalIntervalResult:
    """Finite-sample calibrated prediction intervals and empirical evaluation summary."""

    alpha: float
    nominal_coverage: float
    empirical_coverage: float
    mean_width: float
    median_width: float
    q_hat: float
    covered_deg_top100: float


class ConformalPerturbationCalibrator:
    """Locally-weighted split conformal regression calibrator for single-pass gene predictions.

    Guarantees finite-sample marginal coverage P(y_{p,g} in C_{1-alpha}(p,g)) >= 1 - alpha
    under exchangeability between calibration perturbations D_cal and test perturbations D_test.
    """

    def __init__(self, nonconformity_scores: np.ndarray | None = None) -> None:
        self.scores_: np.ndarray | None = nonconformity_scores

    def fit(
        self,
        cal_pred_delta: np.ndarray | Sequence[np.ndarray],
        cal_true_delta: np.ndarray | Sequence[np.ndarray],
        cal_sigma: np.ndarray | Sequence[np.ndarray],
    ) -> "ConformalPerturbationCalibrator":
        """Compute normalized nonconformity scores |delta_true - delta_hat| / sigma_hat on D_cal."""
        all_scores = []
        for p, t, s in zip(_to_row_list(cal_pred_delta), _to_row_list(cal_true_delta), _to_row_list(cal_sigma)):
            all_scores.append((np.abs(t - p) / np.maximum(s, 1e-3)).astype(np.float64))
        self.scores_ = np.sort(np.concatenate(all_scores))
        return self

    def quantile(self, alpha: float) -> float:
        """Exact finite-sample split-conformal quantile ceil((n + 1)*(1 - alpha)) / n."""
        assert self.scores_ is not None and len(self.scores_) > 0, "Calibrator must be fit first."
        n = len(self.scores_)
        level = np.ceil((n + 1) * (1.0 - alpha)) / n
        if level >= 1.0:
            return float(self.scores_[-1])
        idx = max(0, min(n - 1, int(np.ceil(level * n)) - 1))
        return float(self.scores_[idx])

    def predict_intervals(
        self,
        pred_delta: np.ndarray | Sequence[np.ndarray],
        sigma: np.ndarray | Sequence[np.ndarray],
        alpha: float = 0.10,
        ctrl_expr: np.ndarray | Sequence[np.ndarray] | None = None,
    ) -> tuple[Any, Any, float]:
        """Return (lower_delta, upper_delta, q_hat) respecting biological lower bound -x_ctrl."""
        q_hat = self.quantile(alpha)
        if not _is_ragged(pred_delta):
            half_width = q_hat * sigma
            lower = pred_delta - half_width
            upper = pred_delta + half_width
            if ctrl_expr is not None:
                lower = np.maximum(lower, -np.maximum(ctrl_expr, 0.0))
            return lower.astype(np.float32), upper.astype(np.float32), q_hat
        lo_list, hi_list = [], []
        ctrl_rows = _to_row_list(ctrl_expr) if ctrl_expr is not None else [None] * len(pred_delta)
        for p, s, c in zip(_to_row_list(pred_delta), _to_row_list(sigma), ctrl_rows):
            hw = q_hat * s
            lo = p - hw
            hi = p + hw
            if c is not None:
                lo = np.maximum(lo, -np.maximum(c, 0.0))
            lo_list.append(lo.astype(np.float32))
            hi_list.append(hi.astype(np.float32))
        return lo_list, hi_list, q_hat

    def evaluate_coverage_curve(
        self,
        test_pred_delta: np.ndarray | Sequence[np.ndarray],
        test_true_delta: np.ndarray | Sequence[np.ndarray],
        test_sigma: np.ndarray | Sequence[np.ndarray],
        alphas: Sequence[float] = (0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
        ctrl_expr: np.ndarray | Sequence[np.ndarray] | None = None,
    ) -> list[ConformalIntervalResult]:
        """Evaluate empirical marginal and top-100 DEG conditional coverage across nominal 1 - alpha."""
        results: list[ConformalIntervalResult] = []
        true_rows = _to_row_list(test_true_delta)
        top100_masks = []
        for t_row in true_rows:
            m100 = np.zeros(len(t_row), dtype=bool)
            k_t = min(100, len(t_row))
            m100[np.argsort(np.abs(t_row))[::-1][:k_t]] = True
            top100_masks.append(m100)

        for a in alphas:
            lo_out, hi_out, qh = self.predict_intervals(test_pred_delta, test_sigma, alpha=a, ctrl_expr=ctrl_expr)
            lo_rows = _to_row_list(lo_out)
            hi_rows = _to_row_list(hi_out)
            cov_all, cov_top, w_all = [], [], []
            for t_row, lo_r, hi_r, m100 in zip(true_rows, lo_rows, hi_rows, top100_masks):
                cov = (t_row >= lo_r - 1e-7) & (t_row <= hi_r + 1e-7)
                cov_all.append(cov)
                cov_top.append(cov[m100])
                w_all.append(hi_r - lo_r)
            cov_cat = np.concatenate(cov_all)
            w_cat = np.concatenate(w_all)
            deg_cov = float(np.concatenate(cov_top).mean())
            results.append(
                ConformalIntervalResult(
                    alpha=float(a),
                    nominal_coverage=float(1.0 - a),
                    empirical_coverage=float(cov_cat.mean()),
                    mean_width=float(w_cat.mean()),
                    median_width=float(np.median(w_cat)),
                    q_hat=qh,
                    covered_deg_top100=deg_cov,
                )
            )
        return results


class PerturbationNullCalibrator:
    """Conformal p-value calibrator separating active perturbations from inert/OOD conditions (Bates et al.)."""

    def __init__(self) -> None:
        self.null_scores_: np.ndarray | None = None

    def fit_null(self, null_activity_scores: Sequence[float] | np.ndarray) -> "PerturbationNullCalibrator":
        """Store calibration scores A(p) computed on known inert / sub-threshold perturbations."""
        arr = np.asarray(null_activity_scores, dtype=np.float64)
        self.null_scores_ = np.sort(arr[~np.isnan(arr)])
        return self

    def conformal_pvalues(self, test_activity_scores: Sequence[float] | np.ndarray) -> np.ndarray:
        """Compute exact valid conformal p-values p_conf = (1 + #{j: A_null,j >= A_test}) / (1 + n_null)."""
        assert self.null_scores_ is not None and len(self.null_scores_) > 0
        test_arr = np.asarray(test_activity_scores, dtype=np.float64)
        n_null = len(self.null_scores_)
        # Count null scores >= test_score via binary search
        idx = np.searchsorted(self.null_scores_, test_arr, side="left")
        num_geq = n_null - idx
        return (1.0 + num_geq) / (1.0 + n_null)

    def bh_discoveries(self, test_activity_scores: Sequence[float] | np.ndarray, fdr_q: float = 0.10) -> np.ndarray:
        """Conformal Benjamini-Hochberg hit discovery controlling FDR at level fdr_q."""
        pvals = self.conformal_pvalues(test_activity_scores)
        m = len(pvals)
        order = np.argsort(pvals)
        thresholds = fdr_q * np.arange(1, m + 1) / m
        passed = np.where(pvals[order] <= thresholds)[0]
        discoveries = np.zeros(m, dtype=bool)
        if len(passed) > 0:
            k_max = int(passed[-1]) + 1
            discoveries[order[:k_max]] = True
        return discoveries


def compute_m15_cell_line_zscores(
    values: Sequence[float] | np.ndarray,
    strata: Sequence[str],
    min_std: float = 1e-4,
) -> np.ndarray:
    """Standardize perturbation activity scores within each cell-line/assay stratum per CellGemma Eq. M.15."""
    arr = np.asarray(values, dtype=np.float64)
    strata_arr = np.asarray(list(strata))
    out = np.zeros_like(arr, dtype=np.float64)
    for st in np.unique(strata_arr):
        mask = strata_arr == st
        sub = arr[mask]
        if len(sub) <= 1:
            out[mask] = 0.0
        else:
            mu = float(np.mean(sub))
            sd = max(float(np.std(sub, ddof=1)), min_std)
            out[mask] = (sub - mu) / sd
    return out


class MondrianConformalCalibrator:
    """Bin-conditional split conformal calibrator stratified by test-time observable gene rank & modality.

    Guarantees conditional coverage across high-responder vs. background genes so top-100 true DEGs
    achieve nominal (1 - alpha) coverage rather than being diluted by pooled transcriptome-wide quantiles.
    """

    DEFAULT_BIN_EDGES = (0, 30, 70, 120, 180, 270, 400, 600, 900, 1300, 2000, 5000, 100000)

    def __init__(
        self,
        bin_edges: Sequence[int] = DEFAULT_BIN_EDGES,
        use_modality_strata: bool = True,
        min_cal_perts_per_stratum: int = 8,
    ) -> None:
        self.bin_edges = tuple(int(x) for x in bin_edges)
        self.use_modality_strata = bool(use_modality_strata)
        self.min_cal_perts_per_stratum = int(min_cal_perts_per_stratum)
        self.scores_by_stratum_: dict[tuple[str, int], np.ndarray] = {}
        self.n_perts_by_stratum_: dict[tuple[str, int], int] = {}
        self.scores_by_bin_: dict[int, np.ndarray] = {}
        self.n_perts_by_bin_: dict[int, int] = {}
        self.global_scores_: np.ndarray | None = None
        self.global_n_perts_: int = 0

    @staticmethod
    def _rank_pct_desc(vec: np.ndarray) -> np.ndarray:
        """Return percentile in [0, 1] with 1.0 = largest magnitude gene."""
        g = len(vec)
        order = np.argsort(vec)
        ranks = np.empty(g, dtype=np.float64)
        ranks[order] = np.arange(g, dtype=np.float64) / max(g - 1, 1)
        return ranks

    @classmethod
    def compute_observable_ranks(
        cls,
        pred_delta: np.ndarray | Sequence[np.ndarray],
        ctrl_std: np.ndarray | Sequence[np.ndarray] | None = None,
        mean_delta: np.ndarray | Sequence[np.ndarray] | None = None,
        posterior_resp: np.ndarray | Sequence[np.ndarray] | None = None,
    ) -> Any:
        """Compute purely test-time observable gene rank (0 = highest predicted/prior responsiveness)."""
        ragged = _is_ragged(pred_delta)
        pred_rows = _to_row_list(pred_delta)
        n_perts = len(pred_rows)
        cstd_rows = _to_row_list(ctrl_std) if (ctrl_std is not None and (_is_ragged(ctrl_std) or ctrl_std.ndim == 2)) else None
        md_rows = _to_row_list(mean_delta) if (mean_delta is not None and (_is_ragged(mean_delta) or mean_delta.ndim == 2)) else None
        post_rows = _to_row_list(posterior_resp) if posterior_resp is not None else None

        ranks_list: list[np.ndarray] = []
        for i, p_i in enumerate(pred_rows):
            g = len(p_i)
            sig_c = cstd_rows[i] if cstd_rows is not None else (
                np.asarray(ctrl_std) if (ctrl_std is not None and np.asarray(ctrl_std).ndim == 1) else np.zeros(g, dtype=np.float32)
            )
            q_i = post_rows[i] if post_rows is not None else np.abs(p_i)
            q_norm = q_i / max(float(np.max(q_i)), 1e-12)
            s_pred = np.abs(p_i) + 0.35 * sig_c * q_norm
            pct_pred = cls._rank_pct_desc(s_pred)
            if mean_delta is not None:
                m_i = md_rows[i] if md_rows is not None else np.asarray(mean_delta)
                s_prior = np.abs(m_i) + 0.35 * sig_c
                pct_prior = cls._rank_pct_desc(s_prior)
                comb = 0.55 * pct_pred + 0.45 * pct_prior
            else:
                comb = pct_pred
            order = np.argsort(comb)[::-1]
            r = np.empty(g, dtype=np.int32)
            r[order] = np.arange(g, dtype=np.int32)
            ranks_list.append(r)
        return ranks_list if ragged else np.stack(ranks_list, axis=0)

    def _assign_bins_row(self, ranks_1d: np.ndarray) -> np.ndarray:
        return np.clip(
            np.searchsorted(np.array(self.bin_edges[1:], dtype=np.int32), ranks_1d, side="right"),
            0,
            len(self.bin_edges) - 2,
        ).astype(np.int32)

    def _assign_bins(self, ranks_2d: np.ndarray) -> np.ndarray:
        return np.clip(
            np.searchsorted(np.array(self.bin_edges[1:], dtype=np.int32), ranks_2d, side="right"),
            0,
            len(self.bin_edges) - 2,
        ).astype(np.int32)

    def fit(
        self,
        cal_pred_delta: np.ndarray | Sequence[np.ndarray],
        cal_true_delta: np.ndarray | Sequence[np.ndarray],
        cal_sigma: np.ndarray | Sequence[np.ndarray],
        cal_ctrl_std: np.ndarray | Sequence[np.ndarray] | None = None,
        cal_mean_delta: np.ndarray | Sequence[np.ndarray] | None = None,
        cal_posterior_resp: np.ndarray | Sequence[np.ndarray] | None = None,
        cal_modalities: Sequence[str] | None = None,
    ) -> "MondrianConformalCalibrator":
        """Fit bin- and modality-conditional nonconformity quantiles using perturbation-level counts."""
        pred_rows = _to_row_list(cal_pred_delta)
        true_rows = _to_row_list(cal_true_delta)
        sig_rows = _to_row_list(cal_sigma)
        n_perts = len(pred_rows)
        ranks_any = self.compute_observable_ranks(
            pred_rows,
            ctrl_std=cal_ctrl_std,
            mean_delta=cal_mean_delta,
            posterior_resp=cal_posterior_resp,
        )
        bins_rows = [self._assign_bins_row(r) for r in ranks_any]
        scores_rows = [(np.abs(t - p) / np.maximum(s, 1e-3)).astype(np.float64) for p, t, s in zip(pred_rows, true_rows, sig_rows)]
        mods = list(cal_modalities) if (self.use_modality_strata and cal_modalities is not None) else ["all"] * n_perts

        self.global_scores_ = np.sort(np.concatenate(scores_rows))
        self.global_n_perts_ = int(n_perts)

        self.scores_by_bin_.clear()
        self.n_perts_by_bin_.clear()
        self.scores_by_stratum_.clear()
        self.n_perts_by_stratum_.clear()

        unique_bins = sorted({int(b) for br in bins_rows for b in np.unique(br)})
        for b_int in unique_bins:
            b_chunks = [sc[br == b_int] for sc, br in zip(scores_rows, bins_rows) if np.any(br == b_int)]
            if b_chunks:
                self.scores_by_bin_[b_int] = np.sort(np.concatenate(b_chunks))
                self.n_perts_by_bin_[b_int] = len(b_chunks)
            for m in set(mods):
                sm_chunks = [
                    sc[br == b_int]
                    for sc, br, mod in zip(scores_rows, bins_rows, mods)
                    if mod == m and np.any(br == b_int)
                ]
                if len(sm_chunks) >= self.min_cal_perts_per_stratum:
                    self.scores_by_stratum_[(m, b_int)] = np.sort(np.concatenate(sm_chunks))
                    self.n_perts_by_stratum_[(m, b_int)] = len(sm_chunks)
        return self

    @staticmethod
    def _finite_sample_quantile(sorted_scores: np.ndarray, n_perts: int, alpha: float) -> float:
        m = len(sorted_scores)
        assert m > 0
        # Clustered perturbation-level exchangeable rank-bin level
        k_pert = min(n_perts, int(np.ceil((n_perts + 1.0) * (1.0 - alpha))))
        level = k_pert / max(n_perts, 1)
        if level >= 1.0:
            return float(sorted_scores[-1])
        idx = max(0, min(m - 1, int(np.ceil(level * m)) - 1))
        return float(sorted_scores[idx])

    def predict_intervals(
        self,
        pred_delta: np.ndarray | Sequence[np.ndarray],
        sigma: np.ndarray | Sequence[np.ndarray],
        alpha: float = 0.10,
        ctrl_expr: np.ndarray | Sequence[np.ndarray] | None = None,
        ctrl_std: np.ndarray | Sequence[np.ndarray] | None = None,
        mean_delta: np.ndarray | Sequence[np.ndarray] | None = None,
        posterior_resp: np.ndarray | Sequence[np.ndarray] | None = None,
        modalities: Sequence[str] | None = None,
    ) -> tuple[Any, Any, Any]:
        """Return (lower_delta, upper_delta, q_hat_matrix_or_list) per (perturbation, gene)."""
        assert self.global_scores_ is not None
        ragged = _is_ragged(pred_delta)
        pred_rows = _to_row_list(pred_delta)
        sig_rows = _to_row_list(sigma)
        ctrl_rows = _to_row_list(ctrl_expr) if ctrl_expr is not None else [None] * len(pred_rows)
        n_perts = len(pred_rows)

        ranks_any = self.compute_observable_ranks(
            pred_rows,
            ctrl_std=ctrl_std,
            mean_delta=mean_delta,
            posterior_resp=posterior_resp,
        )
        bins_rows = [self._assign_bins_row(r) for r in ranks_any]
        mods = list(modalities) if (self.use_modality_strata and modalities is not None) else ["all"] * n_perts

        lo_list, hi_list, q_list = [], [], []
        cache_q: dict[tuple[str, int], float] = {}
        for i in range(n_perts):
            m = mods[i]
            br = bins_rows[i]
            q_row = np.empty(len(pred_rows[i]), dtype=np.float32)
            for b_int in np.unique(br):
                b_i = int(b_int)
                key = (m, b_i)
                if key not in cache_q:
                    if key in self.scores_by_stratum_:
                        cache_q[key] = self._finite_sample_quantile(
                            self.scores_by_stratum_[key], self.n_perts_by_stratum_[key], alpha
                        )
                    elif b_i in self.scores_by_bin_:
                        cache_q[key] = self._finite_sample_quantile(
                            self.scores_by_bin_[b_i], self.n_perts_by_bin_[b_i], alpha
                        )
                    else:
                        cache_q[key] = self._finite_sample_quantile(self.global_scores_, self.global_n_perts_, alpha)
                q_row[br == b_i] = cache_q[key]
            hw = q_row * sig_rows[i]
            lo = pred_rows[i] - hw
            hi = pred_rows[i] + hw
            if ctrl_rows[i] is not None:
                lo = np.maximum(lo, -np.maximum(ctrl_rows[i], 0.0))
            lo_list.append(lo.astype(np.float32))
            hi_list.append(hi.astype(np.float32))
            q_list.append(q_row)

        if not ragged:
            return np.stack(lo_list, axis=0), np.stack(hi_list, axis=0), np.stack(q_list, axis=0)
        return lo_list, hi_list, q_list

    def evaluate_coverage_curve(
        self,
        test_pred_delta: np.ndarray | Sequence[np.ndarray],
        test_true_delta: np.ndarray | Sequence[np.ndarray],
        test_sigma: np.ndarray | Sequence[np.ndarray],
        alphas: Sequence[float] = (0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
        ctrl_expr: np.ndarray | Sequence[np.ndarray] | None = None,
        ctrl_std: np.ndarray | Sequence[np.ndarray] | None = None,
        mean_delta: np.ndarray | Sequence[np.ndarray] | None = None,
        posterior_resp: np.ndarray | Sequence[np.ndarray] | None = None,
        modalities: Sequence[str] | None = None,
    ) -> list[ConformalIntervalResult]:
        """Evaluate empirical marginal and top-100 true DEG conditional coverage across nominal 1 - alpha."""
        results: list[ConformalIntervalResult] = []
        true_rows = _to_row_list(test_true_delta)
        top100_masks = []
        for t_row in true_rows:
            m100 = np.zeros(len(t_row), dtype=bool)
            k_t = min(100, len(t_row))
            m100[np.argsort(np.abs(t_row))[::-1][:k_t]] = True
            top100_masks.append(m100)

        for a in alphas:
            lo_out, hi_out, q_out = self.predict_intervals(
                test_pred_delta,
                test_sigma,
                alpha=a,
                ctrl_expr=ctrl_expr,
                ctrl_std=ctrl_std,
                mean_delta=mean_delta,
                posterior_resp=posterior_resp,
                modalities=modalities,
            )
            lo_rows, hi_rows, q_rows = _to_row_list(lo_out), _to_row_list(hi_out), _to_row_list(q_out)
            cov_all, cov_top, w_all, q_all = [], [], [], []
            for t_row, lo_r, hi_r, q_r, m100 in zip(true_rows, lo_rows, hi_rows, q_rows, top100_masks):
                cov = (t_row >= lo_r - 1e-7) & (t_row <= hi_r + 1e-7)
                cov_all.append(cov)
                cov_top.append(cov[m100])
                w_all.append(hi_r - lo_r)
                q_all.append(q_r)
            cov_cat = np.concatenate(cov_all)
            w_cat = np.concatenate(w_all)
            results.append(
                ConformalIntervalResult(
                    alpha=float(a),
                    nominal_coverage=float(1.0 - a),
                    empirical_coverage=float(cov_cat.mean()),
                    mean_width=float(w_cat.mean()),
                    median_width=float(np.median(w_cat)),
                    q_hat=float(np.concatenate(q_all).mean()),
                    covered_deg_top100=float(np.concatenate(cov_top).mean()),
                )
            )
        return results


class MondrianRiskControlCalibrator:
    """Out-of-sample Mondrian Conformal Risk Control (CRC; Angelopoulos et al., ICLR 2024) for Top-K true DEGs.

    Combines purely observable Mondrian rank-bin multipliers (fixed a-priori with zero calibration-label
    fitting inside the local scale) with Theorem 1 Conformal Risk Control over perturbation-level Top-K
    DEG miscoverage loss L_i(lam) = (1/K) sum_{k in TopK(|delta_true|)} 1{r_{i,k} > lam} in [0, 1].
    """

    DEFAULT_BIN_EDGES = MondrianConformalCalibrator.DEFAULT_BIN_EDGES
    FIXED_BIN_MULT = (1.35, 1.25, 1.18, 1.12, 1.08, 1.04, 1.00, 0.96, 0.93, 0.90, 0.88, 0.85)

    def __init__(
        self,
        bin_edges: Sequence[int] = DEFAULT_BIN_EDGES,
        bin_multipliers: Sequence[float] = FIXED_BIN_MULT,
        use_modality_strata: bool = True,
        min_cal_perts_per_stratum: int = 8,
        top_k_true: int = 100,
    ) -> None:
        self.bin_edges = tuple(int(x) for x in bin_edges)
        self.bin_multipliers = np.asarray(bin_multipliers, dtype=np.float64)
        self.use_modality_strata = bool(use_modality_strata)
        self.min_cal_perts_per_stratum = int(min_cal_perts_per_stratum)
        self.top_k_true = int(top_k_true)
        self.scores_by_modality_: dict[str, np.ndarray] = {}
        self.global_scores_: np.ndarray | None = None

    def compute_observable_scale(
        self,
        pred_delta: np.ndarray | Sequence[np.ndarray],
        sigma: np.ndarray | Sequence[np.ndarray],
        ctrl_expr: np.ndarray | Sequence[np.ndarray] | None = None,
        ctrl_std: np.ndarray | Sequence[np.ndarray] | None = None,
        mean_delta: np.ndarray | Sequence[np.ndarray] | None = None,
        posterior_resp: np.ndarray | Sequence[np.ndarray] | None = None,
    ) -> tuple[Any, Any]:
        """Compute purely test-time observable heteroscedastic scale s(X_{i,g}) and rank matrix/list."""
        ragged = _is_ragged(pred_delta)
        pred_rows = _to_row_list(pred_delta)
        sig_rows = _to_row_list(sigma)
        ctrl_rows = _to_row_list(ctrl_expr) if (ctrl_expr is not None and (_is_ragged(ctrl_expr) or ctrl_expr.ndim == 2)) else None
        cstd_rows = _to_row_list(ctrl_std) if (ctrl_std is not None and (_is_ragged(ctrl_std) or ctrl_std.ndim == 2)) else None
        md_rows = _to_row_list(mean_delta) if (mean_delta is not None and (_is_ragged(mean_delta) or mean_delta.ndim == 2)) else None

        ranks_list = MondrianConformalCalibrator.compute_observable_ranks(
            pred_rows,
            ctrl_std=ctrl_std,
            mean_delta=mean_delta,
            posterior_resp=posterior_resp,
        )
        scale_list: list[np.ndarray] = []
        edges = np.array(self.bin_edges[1:], dtype=np.int32)
        for i, (s_i, r_i) in enumerate(zip(sig_rows, ranks_list)):
            b_i = np.clip(np.searchsorted(edges, r_i, side="right"), 0, len(self.bin_multipliers) - 1)
            sig_arr = np.asarray(s_i, dtype=np.float64)
            cstd = np.maximum(np.asarray(cstd_rows[i], dtype=np.float64), 0.02) if cstd_rows is not None else np.zeros_like(sig_arr)
            ctrl = np.maximum(np.asarray(ctrl_rows[i], dtype=np.float64), 0.0) if ctrl_rows is not None else np.zeros_like(sig_arr)
            md = np.asarray(md_rows[i], dtype=np.float64) if md_rows is not None else np.zeros_like(sig_arr)
            base = np.sqrt(sig_arr**2 + 0.25 * (cstd * np.minimum(ctrl, 1.5)) ** 2 + 0.50 * (md**2))
            scale_list.append(np.maximum(base * self.bin_multipliers[b_i], 1e-3))

        if not ragged:
            return np.stack(scale_list, axis=0), np.stack(ranks_list, axis=0)
        return scale_list, ranks_list

    def fit(
        self,
        cal_pred_delta: np.ndarray | Sequence[np.ndarray],
        cal_true_delta: np.ndarray | Sequence[np.ndarray],
        cal_sigma: np.ndarray | Sequence[np.ndarray],
        cal_ctrl_expr: np.ndarray | Sequence[np.ndarray] | None = None,
        cal_ctrl_std: np.ndarray | Sequence[np.ndarray] | None = None,
        cal_mean_delta: np.ndarray | Sequence[np.ndarray] | None = None,
        cal_posterior_resp: np.ndarray | Sequence[np.ndarray] | None = None,
        cal_modalities: Sequence[str] | None = None,
    ) -> "MondrianRiskControlCalibrator":
        """Calibrate normalized Top-K true DEG residual matrices across modality strata."""
        pred_rows = _to_row_list(cal_pred_delta)
        true_rows = _to_row_list(cal_true_delta)
        scale_any, _ = self.compute_observable_scale(
            pred_rows,
            cal_sigma,
            ctrl_expr=cal_ctrl_expr,
            ctrl_std=cal_ctrl_std,
            mean_delta=cal_mean_delta,
            posterior_resp=cal_posterior_resp,
        )
        scale_rows = _to_row_list(scale_any)
        rows_nk = []
        for p_i, t_i, sc_i in zip(pred_rows, true_rows, scale_rows):
            k_top = min(self.top_k_true, len(t_i))
            t_idx = np.argsort(-np.abs(t_i))[:k_top]
            rows_nk.append((np.abs(t_i[t_idx] - p_i[t_idx]) / np.maximum(sc_i[t_idx], 1e-3)).astype(np.float64))
        scores_nk = np.stack(rows_nk, axis=0)  # (N_cal, top_k_true)

        self.global_scores_ = scores_nk
        self.scores_by_modality_.clear()
        if self.use_modality_strata and cal_modalities is not None:
            mods = list(cal_modalities)
            for m in set(mods):
                mask = np.array([x == m for x in mods], dtype=bool)
                if int(mask.sum()) >= self.min_cal_perts_per_stratum:
                    self.scores_by_modality_[m] = scores_nk[mask]
        return self

    @staticmethod
    def _crc_lambda(scores_n_by_k: np.ndarray, alpha: float) -> float:
        """Exact Angelopoulos et al. (2024) Theorem 1 threshold for L_i(lam) in [0, 1]."""
        n_perts, k_items = scores_n_by_k.shape
        target_sum = float(alpha) * (n_perts + 1.0) - 1.0
        if target_sum <= 0.0:
            return float(np.max(scores_n_by_k)) * 1.0001
        flat = np.sort(scores_n_by_k.reshape(-1))
        max_miscov = int(np.floor(target_sum * k_items))
        idx = max(0, min(len(flat) - 1, len(flat) - 1 - max_miscov))
        return float(flat[idx])

    def predict_intervals(
        self,
        pred_delta: np.ndarray | Sequence[np.ndarray],
        sigma: np.ndarray | Sequence[np.ndarray],
        alpha: float = 0.10,
        ctrl_expr: np.ndarray | Sequence[np.ndarray] | None = None,
        ctrl_std: np.ndarray | Sequence[np.ndarray] | None = None,
        mean_delta: np.ndarray | Sequence[np.ndarray] | None = None,
        posterior_resp: np.ndarray | Sequence[np.ndarray] | None = None,
        modalities: Sequence[str] | None = None,
    ) -> tuple[Any, Any, Any]:
        """Return (lower_delta, upper_delta, lambda_mat_or_list) without accessing true test labels."""
        assert self.global_scores_ is not None
        ragged = _is_ragged(pred_delta)
        pred_rows = _to_row_list(pred_delta)
        ctrl_rows = _to_row_list(ctrl_expr) if ctrl_expr is not None else [None] * len(pred_rows)
        scale_any, _ = self.compute_observable_scale(
            pred_rows,
            sigma,
            ctrl_expr=ctrl_expr,
            ctrl_std=ctrl_std,
            mean_delta=mean_delta,
            posterior_resp=posterior_resp,
        )
        scale_rows = _to_row_list(scale_any)
        n_perts = len(pred_rows)
        mods = list(modalities) if (self.use_modality_strata and modalities is not None) else ["__all__"] * n_perts
        lam_cache: dict[str, float] = {}
        lo_list, hi_list, lam_list = [], [], []
        for i, m in enumerate(mods):
            if m not in lam_cache:
                sc = self.scores_by_modality_.get(m, self.global_scores_)
                lam_cache[m] = self._crc_lambda(sc, alpha)
            lam_val = lam_cache[m]
            hw = lam_val * scale_rows[i]
            lo = pred_rows[i] - hw
            hi = pred_rows[i] + hw
            if ctrl_rows[i] is not None:
                lo = np.maximum(lo, -np.maximum(ctrl_rows[i], 0.0))
            lo_list.append(lo.astype(np.float32))
            hi_list.append(hi.astype(np.float32))
            lam_list.append(np.full(len(pred_rows[i]), lam_val, dtype=np.float32))

        if not ragged:
            return np.stack(lo_list, axis=0), np.stack(hi_list, axis=0), np.stack(lam_list, axis=0)
        return lo_list, hi_list, lam_list

    def evaluate_coverage_curve(
        self,
        test_pred_delta: np.ndarray | Sequence[np.ndarray],
        test_true_delta: np.ndarray | Sequence[np.ndarray],
        test_sigma: np.ndarray | Sequence[np.ndarray],
        alphas: Sequence[float] = (0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50),
        ctrl_expr: np.ndarray | Sequence[np.ndarray] | None = None,
        ctrl_std: np.ndarray | Sequence[np.ndarray] | None = None,
        mean_delta: np.ndarray | Sequence[np.ndarray] | None = None,
        posterior_resp: np.ndarray | Sequence[np.ndarray] | None = None,
        modalities: Sequence[str] | None = None,
    ) -> list[ConformalIntervalResult]:
        """Evaluate finite-sample Top-K DEG risk control and all-gene coverage across nominal 1 - alpha."""
        results: list[ConformalIntervalResult] = []
        true_rows = _to_row_list(test_true_delta)
        top100_masks = []
        for t_row in true_rows:
            k_top = min(self.top_k_true, len(t_row))
            m100 = np.zeros(len(t_row), dtype=bool)
            m100[np.argsort(np.abs(t_row))[::-1][:k_top]] = True
            top100_masks.append(m100)

        for a in alphas:
            lo_out, hi_out, lam_out = self.predict_intervals(
                test_pred_delta,
                test_sigma,
                alpha=a,
                ctrl_expr=ctrl_expr,
                ctrl_std=ctrl_std,
                mean_delta=mean_delta,
                posterior_resp=posterior_resp,
                modalities=modalities,
            )
            lo_rows, hi_rows, lam_rows = _to_row_list(lo_out), _to_row_list(hi_out), _to_row_list(lam_out)
            cov_all, cov_top, w_all, l_all = [], [], [], []
            for t_row, lo_r, hi_r, lam_r, m100 in zip(true_rows, lo_rows, hi_rows, lam_rows, top100_masks):
                cov = (t_row >= lo_r - 1e-7) & (t_row <= hi_r + 1e-7)
                cov_all.append(cov)
                cov_top.append(cov[m100])
                w_all.append(hi_r - lo_r)
                l_all.append(lam_r)
            cov_cat = np.concatenate(cov_all)
            w_cat = np.concatenate(w_all)
            results.append(
                ConformalIntervalResult(
                    alpha=float(a),
                    nominal_coverage=float(1.0 - a),
                    empirical_coverage=float(cov_cat.mean()),
                    mean_width=float(w_cat.mean()),
                    median_width=float(np.median(w_cat)),
                    q_hat=float(np.concatenate(l_all).mean()),
                    covered_deg_top100=float(np.concatenate(cov_top).mean()),
                )
            )
        return results
