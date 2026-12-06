"""Unit and mathematical verification tests for flash_cellgemma modules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))

from flash_cellgemma.conformal import (
    ConformalPerturbationCalibrator,
    MondrianConformalCalibrator,
    MondrianRiskControlCalibrator,
    PerturbationNullCalibrator,
    compute_m15_cell_line_zscores,
    single_pass_uncertainty_scale,
)
from flash_cellgemma.logit_extractor import (
    FLOPsEstimate,
    SinglePassExtraction,
    SinglePassLogitExtractor,
    estimate_gemma4_e4b_flops,
)
from flash_cellgemma.metrics import (
    bootstrap_ci,
    compute_perturbation_metrics,
    paired_wilcoxon_bh,
    wilcoxon_fdr_scores,
)
from flash_cellgemma.unified_decoder import (
    UnifiedAssayDecoder,
    build_scale_invariant_gene_features,
    compute_assay_covariates_from_control,
)


def main() -> None:
    # 1. Verify FLOPs accounting matches DeepMind Table A.3 / Section A.3.1
    pf_1p, dec_1p, tot_1p = estimate_gemma4_e4b_flops(prompt_len=2100, gen_tokens_per_rollout=0, num_rollouts=1)
    pf_2p, dec_2p, tot_2p = estimate_gemma4_e4b_flops(prompt_len=2100, gen_tokens_per_rollout=2, num_rollouts=1)
    pf_ar1, dec_ar1, tot_ar1 = estimate_gemma4_e4b_flops(prompt_len=2100, gen_tokens_per_rollout=1000, num_rollouts=1)
    pf_ar10, dec_ar10, tot_ar10 = estimate_gemma4_e4b_flops(prompt_len=2100, gen_tokens_per_rollout=1000, num_rollouts=10)
    print(f"FLOPs check:")
    print(f"  1-Pass (L=2100, gen=0):   prefill={pf_1p:.3e}, decode={dec_1p:.3e}, total={tot_1p:.3e}")
    print(f"  2-Pass (L=2100, gen=2):   prefill={pf_2p:.3e}, decode={dec_2p:.3e}, total={tot_2p:.3e}")
    print(f"  AR M=1 (gen=1000 slots):  decode={dec_ar1:.3e} (Report Table A.3: 9.30e+12), total={tot_ar1:.3e}")
    print(f"  AR M=10 (gen=1000 slots): decode={dec_ar10:.3e} (Report M=10:      9.30e+13), total={tot_ar10:.3e}")
    assert 8.5e12 < dec_ar1 < 1.0e13, f"Decode FLOPs per 1000 slots out of range: {dec_ar1:.3e}"

    # 2. Verify UnifiedAssayDecoder non-negativity & training convergence
    rng = np.random.default_rng(123)
    ctrl = rng.exponential(0.4, size=512).astype(np.float32)
    ctrl[:300] = 0.0
    cov = compute_assay_covariates_from_control(ctrl, pseudobulk_k=3.0, known_depth_S=12142.0)
    raw_feats = np.zeros((512, 12), dtype=np.float32)
    raw_feats[:, 0] = rng.integers(0, 2, size=512)
    raw_feats[:, 1] = np.arange(512, dtype=np.float32)
    raw_feats[:, 2] = 250.0
    raw_feats[:, 3] = 250.0
    raw_feats[:, 11] = 1.0
    gf = build_scale_invariant_gene_features(raw_feats, ctrl, cov)
    cov_mat = np.repeat(cov.to_vector()[None, :], 512, axis=0)
    true_delta = (2.0 * raw_feats[:, 0] - 1.0) * 0.5 * np.exp(-raw_feats[:, 1] / 150.0)
    true_delta = np.maximum(true_delta, -ctrl)

    dec = UnifiedAssayDecoder(hidden_dims=(64, 64, 64), asymmetric_alpha=1.0)
    losses = dec.fit(gf[:400], cov_mat[:400], ctrl[:400], true_delta[:400], epochs=15, batch_size=128)
    n_params = dec.count_trainable_parameters()
    assert n_params == 22982, f"Expected 22982 parameters for (64,64,64), got {n_params}"
    preds = dec.predict(gf[400:], cov_mat[400:], ctrl[400:])
    assert np.all(ctrl[400:] + preds >= -1e-5), "Non-negativity constraint violated!"
    assert losses[-1] < losses[0], "UnifiedAssayDecoder loss did not decrease!"
    print(f"UnifiedAssayDecoder smoke test OK: params={n_params}, loss {losses[0]:.5f} -> {losses[-1]:.5f}")

    # 3. Verify Pooled & Mondrian Split Conformal on heteroscedastic active DEGs vs background
    cal_n, test_n, g_dim = 45, 60, 2000
    base_mag = np.exp(-np.arange(g_dim) / 140.0)[None, :]
    cal_true = (rng.normal(0.0, 0.05, size=(cal_n, g_dim)) + rng.normal(0.0, 0.75, size=(cal_n, g_dim)) * base_mag).astype(np.float32)
    cal_pred = (0.4 * cal_true + rng.normal(0.0, 0.02, size=(cal_n, g_dim))).astype(np.float32)
    test_true = (rng.normal(0.0, 0.05, size=(test_n, g_dim)) + rng.normal(0.0, 0.75, size=(test_n, g_dim)) * base_mag).astype(np.float32)
    test_pred = (0.4 * test_true + rng.normal(0.0, 0.02, size=(test_n, g_dim))).astype(np.float32)
    u_cal = np.clip(0.5 + 0.4 * np.sign(cal_pred) * base_mag, 0.05, 0.95).astype(np.float32)
    q_cal = (base_mag / base_mag.sum()).astype(np.float32)
    q_cal = np.repeat(q_cal, cal_n, axis=0)
    q_test = np.repeat((base_mag / base_mag.sum()).astype(np.float32), test_n, axis=0)
    cal_sig = single_pass_uncertainty_scale(u_cal, q_cal, 0.7, pred_delta=cal_pred)
    test_sig = single_pass_uncertainty_scale(
        np.clip(0.5 + 0.4 * np.sign(test_pred) * base_mag, 0.05, 0.95).astype(np.float32),
        q_test,
        0.7,
        pred_delta=test_pred,
    )
    conf = ConformalPerturbationCalibrator().fit(cal_pred, cal_true, cal_sig)
    p_curve = conf.evaluate_coverage_curve(test_pred, test_true, test_sig, alphas=(0.10,))
    mondrian = MondrianConformalCalibrator().fit(
        cal_pred, cal_true, cal_sig, cal_posterior_resp=q_cal, cal_modalities=["chemical"] * cal_n
    )
    m_curve = mondrian.evaluate_coverage_curve(
        test_pred, test_true, test_sig, alphas=(0.05, 0.10, 0.20),
        posterior_resp=q_test, modalities=["chemical"] * test_n
    )
    print(f"  Pooled   nominal=0.90, emp_all={p_curve[0].empirical_coverage:.3f}, top100_deg={p_curve[0].covered_deg_top100:.3f}")
    for pt in m_curve:
        print(
            f"  Mondrian nominal={pt.nominal_coverage:.2f}, emp_all={pt.empirical_coverage:.3f}, "
            f"top100_deg={pt.covered_deg_top100:.3f}, width={pt.mean_width:.3f}"
        )
        assert abs(pt.empirical_coverage - pt.nominal_coverage) < 0.06
        assert pt.covered_deg_top100 >= pt.nominal_coverage - 0.07
    assert abs(m_curve[1].covered_deg_top100 - 0.90) <= 0.03
    assert m_curve[1].covered_deg_top100 > p_curve[0].covered_deg_top100 + 0.15

    crc_cal = MondrianRiskControlCalibrator().fit(
        cal_pred, cal_true, cal_sig,
        cal_ctrl_expr=np.ones_like(cal_true),
        cal_ctrl_std=np.full_like(cal_true, 0.2),
        cal_mean_delta=np.zeros_like(cal_true),
        cal_posterior_resp=q_cal,
        cal_modalities=["chemical"] * cal_n,
    )
    crc_curve = crc_cal.evaluate_coverage_curve(
        test_pred, test_true, test_sig, alphas=(0.10,),
        ctrl_expr=np.ones_like(test_true),
        ctrl_std=np.full_like(test_true, 0.2),
        mean_delta=np.zeros_like(test_true),
        posterior_resp=q_test,
        modalities=["chemical"] * test_n,
    )
    print(
        f"  Mondrian-CRC nominal=0.90, emp_all={crc_curve[0].empirical_coverage:.3f}, "
        f"top100_deg={crc_curve[0].covered_deg_top100:.3f}, width={crc_curve[0].mean_width:.3f}"
    )
    assert 0.86 <= crc_curve[0].covered_deg_top100 <= 0.95

    z_strata = compute_m15_cell_line_zscores([1.0, 3.0, 10.0, 14.0], ["A549", "A549", "H2122", "H2122"])
    assert np.allclose(z_strata, [-0.70710678, 0.70710678, -0.70710678, 0.70710678], atol=1e-5)

    # 4. Verify pure-logit default (blend=0.0) differs from blend=0.25 when prior differs
    dummy_ext = SinglePassExtraction(
        genes=["G1", "G2", "G3"],
        log_p_up=np.array([-1.0, -2.0, -3.0], dtype=np.float32),
        log_p_down=np.array([-3.0, -2.0, -1.0], dtype=np.float32),
        raw_z_up=np.zeros(3, dtype=np.float32),
        raw_z_down=np.zeros(3, dtype=np.float32),
        prob_plus_gate=0.5,
        prob_minus_gate=0.5,
        prob_null_gate=0.0,
        posterior_resp=np.array([0.8, 0.15, 0.05], dtype=np.float32),
        prob_is_up=np.array([0.9, 0.5, 0.1], dtype=np.float32),
        signed_margin=np.zeros(3, dtype=np.float32),
        effective_n_up=2.0,
        effective_n_down=2.0,
        entropy_norm=0.5,
        activity_score=1.2,
        hidden_prompt=np.zeros(8, dtype=np.float32),
        flops=FLOPsEstimate(100, 3, 1, 1.0, 1.0, 2.0, 0.01),
    )
    prior_m = np.array([0.001, 0.01, 0.9], dtype=np.float32)
    r0 = SinglePassLogitExtractor.compute_rank_score(dummy_ext, prior_m, prior_rank_blend=0.0)
    r25 = SinglePassLogitExtractor.compute_rank_score(dummy_ext, prior_m, prior_rank_blend=0.25)
    assert not np.allclose(r0, r25)

    null_cal = PerturbationNullCalibrator().fit_null(rng.normal(0.0, 1.0, size=50))
    pvals = null_cal.conformal_pvalues(np.array([-1.0, 0.0, 3.5, 5.0]))
    assert pvals[-1] < 0.05 and pvals[0] > 0.5
    print("Conformal + Mondrian + M15 smoke test OK!")


if __name__ == "__main__":
    main()
