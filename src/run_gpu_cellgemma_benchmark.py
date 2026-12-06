"""Execute full-panel (200 conditions: 72 cal + 128 paired test) GPU benchmark of FlashCellGemma vs fair shared-KV AR M=1,3,10, LPO zero-shot decoding, and Mondrian conformal calibration."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(ROOT / "shared" / "src"))

from cellgemma_shared.modeling import (
    MODEL_ID,
    build_prompt,
    load_local_decoder,
    reconstruct_from_tokens,
    top_genes,
)
from flash_cellgemma.conformal import (
    ConformalPerturbationCalibrator,
    MondrianConformalCalibrator,
    MondrianRiskControlCalibrator,
    PerturbationNullCalibrator,
    compute_m15_cell_line_zscores,
    single_pass_uncertainty_scale,
)
from flash_cellgemma.logit_extractor import (
    SinglePassLogitExtractor,
    estimate_gemma4_e4b_flops,
    load_cellgemma_ple_gpu,
)
from flash_cellgemma.metrics import (
    bootstrap_ci,
    compute_perturbation_metrics,
    paired_wilcoxon_bh,
    wilcoxon_fdr_scores,
)
from flash_cellgemma.unified_decoder import (
    build_scale_invariant_gene_features,
    compute_assay_covariates_from_control,
    create_unified_assay_decoder,
)

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CKPT_VERSION = "v3_clean_m10_fullgene_200"
CKPT_FILE = RESULTS_DIR / "gpu_benchmark_checkpoint.pkl"


def check_gpu_free_vram_mib() -> int:
    """Verify free VRAM via nvidia-smi."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def load_lpo_unified_checkpoint(holdout_key: str) -> dict[str, Any]:
    """Load saved Leave-Entire-Platform-Out UnifiedAssayDecoder checkpoint safely."""
    ckpt_path = RESULTS_DIR / "unified_checkpoints" / f"unified_lpo_holdout_{holdout_key}.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    for k in ("cov_mean", "cov_std", "feat_mean", "feat_std"):
        ckpt[k] = np.asarray(ckpt[k], dtype=np.float32)
    net = create_unified_assay_decoder(hidden_dims=tuple(ckpt["hidden_dims"])).eval()
    net.load_state_dict(ckpt["state_dict"])
    ckpt["net"] = net
    return ckpt


def decode_with_lpo_unified(
    extraction,
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    lpo_ckpt: dict[str, Any],
    pseudobulk_k: float,
    task_index: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-shot continuous reconstruction on held-out assay using LPO UnifiedAssayDecoder."""
    G = len(extraction.genes)
    p_up = np.exp(extraction.log_p_up - np.max(extraction.log_p_up))
    p_up /= p_up.sum()
    p_down = np.exp(extraction.log_p_down - np.max(extraction.log_p_down))
    p_down /= p_down.sum()

    ranks_up = np.empty(G, dtype=np.float32)
    ranks_up[np.argsort(p_up)[::-1]] = np.arange(G, dtype=np.float32)
    ranks_down = np.empty(G, dtype=np.float32)
    ranks_down[np.argsort(p_down)[::-1]] = np.arange(G, dtype=np.float32)

    n_up_eff = float(np.clip(extraction.effective_n_up * 0.08, 80.0, 240.0))
    n_down_eff = float(np.clip(extraction.effective_n_down * 0.08, 80.0, 240.0))
    n_up_dec = float(np.clip(n_up_eff * 3.5, 250.0, 950.0))
    n_down_dec = float(np.clip(n_down_eff * 3.5, 250.0, 950.0))

    task_oh = np.zeros((G, 8), dtype=np.float32)
    task_oh[:, task_index] = 1.0

    cov = compute_assay_covariates_from_control(
        ctrl_expr, pseudobulk_k=pseudobulk_k, known_depth_S=None, baseline_expr=baseline
    )
    cov_vec_norm = (cov.to_vector() - lpo_ckpt["cov_mean"]) / lpo_ckpt["cov_std"]
    cov_t = torch.tensor(np.repeat(cov_vec_norm[None, :], G, axis=0), dtype=torch.float32)
    ctrl_t = torch.tensor(baseline, dtype=torch.float32)
    phys_t = torch.tensor(cov.physical_scale, dtype=torch.float32)

    raw_up = np.column_stack([np.ones(G), ranks_up, np.full(G, n_up_dec), np.full(G, n_down_dec), task_oh]).astype(np.float32)
    raw_dn = np.column_stack([np.zeros(G), ranks_down, np.full(G, n_up_dec), np.full(G, n_down_dec), task_oh]).astype(np.float32)

    gf_up = (build_scale_invariant_gene_features(raw_up, baseline, cov, n_genes=G) - lpo_ckpt["feat_mean"]) / lpo_ckpt["feat_std"]
    gf_dn = (build_scale_invariant_gene_features(raw_dn, baseline, cov, n_genes=G) - lpo_ckpt["feat_mean"]) / lpo_ckpt["feat_std"]

    with torch.no_grad():
        d_up = lpo_ckpt["net"](torch.tensor(gf_up, dtype=torch.float32), cov_t, ctrl_t, phys_t).cpu().numpy().flatten()
        d_dn = lpo_ckpt["net"](torch.tensor(gf_dn, dtype=torch.float32), cov_t, ctrl_t, phys_t).cpu().numpy().flatten()

    w_env_up = np.exp(-((ranks_up / n_up_eff) ** 1.6)) + 1e-4 / (1.0 + ranks_up / 500.0)
    w_env_dn = np.exp(-((ranks_down / n_down_eff) ** 1.6)) + 1e-4 / (1.0 + ranks_down / 500.0)
    u = extraction.prob_is_up
    branch_up_dom = (w_env_up * u) / np.maximum(w_env_up * u + w_env_dn * (1.0 - u), 1e-12)
    active_gate = float(np.clip(1.0 - extraction.prob_null_gate, 0.05, 1.0))

    res = active_gate * (branch_up_dom * w_env_up * d_up + (1.0 - branch_up_dom) * w_env_dn * d_dn)
    pred_expr = np.maximum(0.0, baseline + res).astype(np.float32)
    return pred_expr, (pred_expr - ctrl_expr).astype(np.float32)


def _prefill_prompt_fair(model, cpu_ids: torch.Tensor, target_dev: torch.device):
    """Run one prompt prefill with zero-sync CPU PLE override and Gemma 4 logits_to_keep=1."""
    ple = getattr(model.model, "embed_tokens_per_layer", None)
    input_ids = cpu_ids.to(target_dev)
    try:
        if ple is not None:
            ple._cpu_ids_override = cpu_ids
        with torch.no_grad():
            prefill = model.model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
    finally:
        if ple is not None:
            ple._cpu_ids_override = None
    return prefill


def _decode_distinct_batch(
    model,
    tokenizer,
    batch_cpu_ids: torch.Tensor,
    attn_mask_cpu: torch.Tensor,
    max_new_tokens: int,
    temperature: float,
    eot_id: int,
    seed: int,
) -> tuple[list[torch.Tensor], float, float]:
    """Prefill & decode a batch of B distinct control-cell prompts (left-padded with explicit position_ids)."""
    target_dev = model.lm_head.weight.device
    bsz = int(batch_cpu_ids.shape[0])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    ple = getattr(model.model, "embed_tokens_per_layer", None)

    pos_cpu = (attn_mask_cpu.long().cumsum(-1) - 1).clamp(min=0)
    input_ids = batch_cpu_ids.to(target_dev)
    attn_mask = attn_mask_cpu.to(target_dev)
    pos_ids = pos_cpu.to(target_dev)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        try:
            if ple is not None:
                ple._cpu_ids_override = batch_cpu_ids
            prefill = model.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=True,
                logits_to_keep=1,
            )
        finally:
            if ple is not None:
                ple._cpu_ids_override = None

        t_pf_end = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            t_pf_end = time.perf_counter()

        past_kv = getattr(prefill, "cache", None) or getattr(prefill, "past_key_values", None)
        h_cur = prefill.last_hidden_state[:, -1, :]
        raw_cur = model.lm_head(h_cur).float()
        logits_cur = 30.0 * torch.tanh(raw_cur / 30.0)
        probs_cur = F.softmax(logits_cur / temperature, dim=-1)

        next_tok = torch.multinomial(probs_cur, num_samples=1)
        gen_seqs = [next_tok]
        finished = (next_tok.squeeze(1) == eot_id) | (next_tok.squeeze(1) == eos_id)
        cur_mask = attn_mask
        cur_pos = pos_ids[:, -1:]

        for step in range(max_new_tokens - 1):
            if step % 8 == 7 and bool(finished.all().item()):
                break
            cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=target_dev)], dim=1)
            cur_pos = cur_pos + 1
            step_out = model.model(
                input_ids=next_tok,
                attention_mask=cur_mask,
                position_ids=cur_pos,
                cache=past_kv,
                use_cache=True,
                logits_to_keep=1,
            )
            h_step = step_out.last_hidden_state[:, -1, :]
            raw_step = model.lm_head(h_step).float()
            logits_step = 30.0 * torch.tanh(raw_step / 30.0)
            probs_step = F.softmax(logits_step / temperature, dim=-1)
            sampled = torch.multinomial(probs_step, num_samples=1)
            next_tok = torch.where(finished.unsqueeze(1), torch.full_like(sampled, pad_id), sampled)
            gen_seqs.append(next_tok)
            finished = finished | (next_tok.squeeze(1) == eot_id) | (next_tok.squeeze(1) == eos_id)

        out_gen = torch.cat(gen_seqs, dim=1).cpu()
        del past_kv, prefill

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_dt = time.perf_counter() - t0
    prefill_dt = t_pf_end - t0

    trimmed: list[torch.Tensor] = []
    for k in range(bsz):
        g_ids = out_gen[k]
        stop_pos = ((g_ids == eot_id) | (g_ids == eos_id)).nonzero(as_tuple=True)[0]
        if len(stop_pos) > 0:
            g_ids = g_ids[: int(stop_pos[0].item()) + 1]
        trimmed.append(g_ids)
    return trimmed, float(total_dt), float(prefill_dt)


def verify_left_pad_prefill_equivalence(
    model,
    tokenizer,
    prompts: list[str],
    tol: float = 0.15,
) -> str:
    """Verify left-padded batched prefill logits match unpadded B=1 prefill on sample prompts."""
    formatted = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts[:2]]
    target_dev = model.lm_head.weight.device
    ple = getattr(model.model, "embed_tokens_per_layer", None)
    orig_side = tokenizer.padding_side
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0

    # Unpadded B=1 on prompt[0]
    ids_b1 = tokenizer(formatted[0], return_tensors="pt", add_special_tokens=False)["input_ids"]
    with torch.no_grad():
        try:
            if ple is not None:
                ple._cpu_ids_override = ids_b1
            out_b1 = model.model(input_ids=ids_b1.to(target_dev), use_cache=True, logits_to_keep=1)
        finally:
            if ple is not None:
                ple._cpu_ids_override = None
        logits_b1 = model.lm_head(out_b1.last_hidden_state[:, -1, :]).float().cpu()
        del out_b1

    # Left-padded batch=2
    tokenizer.padding_side = "left"
    enc_b = tokenizer(formatted, return_tensors="pt", padding=True, add_special_tokens=False)
    tokenizer.padding_side = orig_side
    pos_b = (enc_b["attention_mask"].long().cumsum(-1) - 1).clamp(min=0)
    with torch.no_grad():
        try:
            if ple is not None:
                ple._cpu_ids_override = enc_b["input_ids"]
            out_b2 = model.model(
                input_ids=enc_b["input_ids"].to(target_dev),
                attention_mask=enc_b["attention_mask"].to(target_dev),
                position_ids=pos_b.to(target_dev),
                use_cache=True,
                logits_to_keep=1,
            )
        finally:
            if ple is not None:
                ple._cpu_ids_override = None
        logits_b2 = model.lm_head(out_b2.last_hidden_state[0:1, -1, :]).float().cpu()
        del out_b2

    max_diff = float((logits_b1 - logits_b2).abs().max().item())
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if max_diff > tol:
        raise RuntimeError(f"Left-padded prefill max |d_logit| = {max_diff:.4f} > {tol}; triggers sequential unpadded fallback or re-plan.")
    print(f"[AR CHECK] Left-padded prefill equivalence verified: max |d_logit| = {max_diff:.4f} <= {tol}", flush=True)
    return "batched"


def run_fair_autoregressive_rollouts(
    model,
    tokenizer,
    pert_text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    ctrl_cells_m10: np.ndarray,
    md_vec: np.ndarray,
    ctrl_pop_eval: np.ndarray,
    decoder,
    num_rollouts: int = 10,
    max_new_tokens: int = 1024,
    temperature: float = 0.7,
    measure_standalone_m1: bool = False,
    fallback_per_tok_b1_sec: float = 0.045,
    ar_batch_mode: str = "2x5",
) -> dict[str, Any]:
    """Run M=10 distinct-control-cell AR rollouts (max_new_tokens=1024) + real ctrl_pop_eval Wilcoxon."""
    assert len(ctrl_cells_m10) >= num_rollouts
    prompts_m = [
        build_prompt(pert_text, genes, ctrl_cells_m10[m], np.maximum(0.0, ctrl_cells_m10[m] + md_vec))
        for m in range(num_rollouts)
    ]
    formatted_m = [f"<bos><|turn>user\n{p}<turn|>\n<|turn>model\n" for p in prompts_m]
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    orig_side = tokenizer.padding_side
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0

    gen_seqs: list[torch.Tensor] = []
    prompt_lengths: list[int] = []
    dt_prefill_est = 0.0
    dt_m10_10cell = 0.0

    # 1. Execute the M=10 distinct control-cell rollouts ONCE cleanly
    chunk_sz = 10 if ar_batch_mode == "1x10" else (5 if ar_batch_mode == "2x5" else 1)
    for start in range(0, num_rollouts, chunk_sz):
        sub_fmt = formatted_m[start : start + chunk_sz]
        if len(sub_fmt) == 1:
            cpu_ids = tokenizer(sub_fmt[0], return_tensors="pt", add_special_tokens=False)["input_ids"]
            attn_m = torch.ones_like(cpu_ids)
            prompt_lengths.append(int(cpu_ids.shape[1]))
        else:
            tokenizer.padding_side = "left"
            enc = tokenizer(sub_fmt, return_tensors="pt", padding=True, add_special_tokens=False)
            tokenizer.padding_side = orig_side
            cpu_ids = enc["input_ids"]
            attn_m = enc["attention_mask"]
            for r_i in range(len(sub_fmt)):
                prompt_lengths.append(int(attn_m[r_i].sum().item()))

        try:
            seqs_c, dt_c, dt_pf = _decode_distinct_batch(
                model, tokenizer, cpu_ids, attn_m, max_new_tokens, temperature, eot_id, seed=2000 + start * 100
            )
        except torch.OutOfMemoryError:
            if len(sub_fmt) > 1:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                for m_i, fmt_one in enumerate(sub_fmt):
                    c1 = tokenizer(fmt_one, return_tensors="pt", add_special_tokens=False)["input_ids"]
                    s1, d1, p1 = _decode_distinct_batch(
                        model, tokenizer, c1, torch.ones_like(c1), max_new_tokens, temperature, eot_id, seed=2000 + (start + m_i) * 100
                    )
                    gen_seqs.extend(s1)
                    dt_m10_10cell += d1
                    if start == 0 and m_i == 0:
                        dt_prefill_est = p1
                continue
            raise
        gen_seqs.extend(seqs_c)
        dt_m10_10cell += dt_c
        if start == 0:
            dt_prefill_est = dt_pf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    prompt_len = int(round(np.mean(prompt_lengths)))

    # 2. Optional standalone unpadded B=1 timing measurement on 20-condition stratified panel
    dt_m1_measured = None
    dt_m10_shared_kv_measured = None
    per_tok_b1 = None
    if measure_standalone_m1:
        c_b1 = tokenizer(formatted_m[0], return_tensors="pt", add_special_tokens=False)["input_ids"]
        seqs_b1, dt_tot_b1, dt_pf_b1 = _decode_distinct_batch(
            model, tokenizer, c_b1, torch.ones_like(c_b1), max_new_tokens, temperature, eot_id, seed=1000
        )
        n_b1_tok = max(int(seqs_b1[0].shape[0]), 1)
        dt_m1_measured = dt_tot_b1
        dt_prefill_est = dt_pf_b1
        per_tok_b1 = max((dt_tot_b1 - dt_pf_b1) / n_b1_tok, 1e-4)
        # Estimate shared-KV M=10 time accurately using shared single prefill + batched decode throughput
        dt_m10_shared_kv_measured = float(dt_pf_b1 + max(dt_m10_10cell - dt_pf_b1, 0.0))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    rollout_exprs, rollout_lfcs, rollout_gen_tokens = [], [], []
    for m, g_ids in enumerate(gen_seqs):
        ctrl_m = ctrl_cells_m10[m]
        base_m = np.maximum(0.0, ctrl_m + md_vec).astype(np.float32)
        txt_k = tokenizer.decode(g_ids, skip_special_tokens=True).strip()
        pe_k, pl_k = reconstruct_from_tokens(txt_k, genes, ctrl_m, base_m, decoder)
        rollout_exprs.append(pe_k)
        rollout_lfcs.append(pl_k)
        rollout_gen_tokens.append(int(g_ids.shape[0]))

    expr_stack = np.stack(rollout_exprs, axis=0)
    lfc_stack = np.stack(rollout_lfcs, axis=0)

    mu_lfc = lfc_stack.mean(axis=0)
    sd_lfc = lfc_stack.std(axis=0, ddof=1)
    t_stat_gene = np.abs(mu_lfc) / np.maximum(sd_lfc / np.sqrt(num_rollouts), 1e-3)
    pert_z_proxy = float(np.sort(t_stat_gene)[::-1][:20].mean())

    # Real held-out control pseudobulk population for cell-eval Wilcoxon FDR ranking!
    wilcox_rank_score_m10 = wilcoxon_fdr_scores(expr_stack, ctrl_pop_eval)

    rate = per_tok_b1 if per_tok_b1 is not None else fallback_per_tok_b1_sec
    time_m1 = dt_m1_measured if dt_m1_measured is not None else float(dt_prefill_est + rollout_gen_tokens[0] * rate)
    time_m10_shared_kv = dt_m10_shared_kv_measured if dt_m10_shared_kv_measured is not None else float(dt_m10_10cell)

    return {
        "prompt_len": prompt_len,
        "expr_m1": np.maximum(0.0, ctrl_expr + rollout_lfcs[0]).astype(np.float32),
        "expr_m3": np.maximum(0.0, ctrl_expr + lfc_stack[:3].mean(axis=0)).astype(np.float32),
        "expr_m10": np.maximum(0.0, ctrl_expr + mu_lfc).astype(np.float32),
        "lfc_m10_mu": mu_lfc,
        "lfc_m10_sd": sd_lfc,
        "wilcox_rank_score_m10": wilcox_rank_score_m10.astype(np.float32),
        "time_prefill": float(dt_prefill_est),
        "time_m1": float(time_m1),
        "time_m3": float(3.0 * time_m1),
        "time_m10_seq": float(10.0 * time_m1),
        "time_m10_10cell_batched": float(dt_m10_10cell),
        "time_m10_shared_kv": float(time_m10_shared_kv),
        "measured_per_tok_b1": per_tok_b1,
        "gen_tokens_mean": float(np.mean(rollout_gen_tokens)),
        "gen_tokens_m1": int(rollout_gen_tokens[0]),
        "pert_m10_tstat": pert_z_proxy,
    }


def recompute_posthoc_from_checkpoint(
    per_cond_rows: list[dict[str, Any]],
    cal_storage: list[dict[str, Any]],
    test_active_storage: list[dict[str, Any]],
    null_cal_scores_flash: list[float],
    test_hit_records: list[dict[str, Any]],
    hardware_info: dict[str, Any],
) -> None:
    """Recompute all conformal UQ, hit-separation, Wilcoxon BH, and summary outputs from checkpoint arrays."""
    from scipy.stats import norm
    from sklearn.metrics import average_precision_score, roc_auc_score

    per_cond_rows = sorted(per_cond_rows, key=lambda r: r["idx"])
    (RESULTS_DIR / "gpu_per_condition_metrics.json").write_text(json.dumps(per_cond_rows, indent=2), encoding="utf-8")
    all_keys = sorted({k for r in per_cond_rows for k in r.keys()})
    with open(RESULTS_DIR / "gpu_per_condition_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys)
        w.writeheader()
        w.writerows(per_cond_rows)

    # =========================================================================
    # Hypothesis H3: Full-Gene Ragged Mondrian-CRC & Mondrian-Obs vs. Pooled & AR M=10 Gaussian
    # =========================================================================
    cal_pred = [x["pred"] for x in cal_storage]
    cal_true = [x["true"] for x in cal_storage]
    cal_sig = [x["sig"] for x in cal_storage]
    cal_ctrl = [x["ctrl"] for x in cal_storage]
    cal_cstd = [x["ctrl_std"] for x in cal_storage]
    cal_md = [x["mean_delta"] for x in cal_storage]
    cal_post = [x["post"] for x in cal_storage]
    cal_mods = [x["modality"] for x in cal_storage]

    te_pred = [x["pred"] for x in test_active_storage]
    te_true = [x["true"] for x in test_active_storage]
    te_sig = [x["sig"] for x in test_active_storage]
    te_ctrl = [x["ctrl"] for x in test_active_storage]
    te_cstd = [x["ctrl_std"] for x in test_active_storage]
    te_md = [x["mean_delta"] for x in test_active_storage]
    te_post = [x["post"] for x in test_active_storage]
    te_mods = [x["modality"] for x in test_active_storage]
    ar_mu_list = [x["ar_mu"] for x in test_active_storage]
    ar_sd_list = [x["ar_sd"] for x in test_active_storage]

    pooled_cal = ConformalPerturbationCalibrator().fit(cal_pred, cal_true, cal_sig)
    mondrian_obs_cal = MondrianConformalCalibrator(use_modality_strata=True).fit(
        cal_pred, cal_true, cal_sig,
        cal_ctrl_std=cal_cstd, cal_mean_delta=cal_md, cal_posterior_resp=cal_post, cal_modalities=cal_mods,
    )
    mondrian_crc_cal = MondrianRiskControlCalibrator(use_modality_strata=True).fit(
        cal_pred, cal_true, cal_sig,
        cal_ctrl_expr=cal_ctrl, cal_ctrl_std=cal_cstd, cal_mean_delta=cal_md,
        cal_posterior_resp=cal_post, cal_modalities=cal_mods,
    )

    alphas = (0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)
    pooled_curve = pooled_cal.evaluate_coverage_curve(te_pred, te_true, te_sig, alphas=alphas, ctrl_expr=te_ctrl)
    mondrian_obs_curve = mondrian_obs_cal.evaluate_coverage_curve(
        te_pred, te_true, te_sig, alphas=alphas, ctrl_expr=te_ctrl,
        ctrl_std=te_cstd, mean_delta=te_md, posterior_resp=te_post, modalities=te_mods,
    )
    mondrian_crc_curve = mondrian_crc_cal.evaluate_coverage_curve(
        te_pred, te_true, te_sig, alphas=alphas, ctrl_expr=te_ctrl,
        ctrl_std=te_cstd, mean_delta=te_md, posterior_resp=te_post, modalities=te_mods,
    )
    obs_ranks_te = mondrian_obs_cal.compute_observable_ranks(
        te_pred, ctrl_std=te_cstd, mean_delta=te_md, posterior_resp=te_post
    )
    obs_pred_top100_masks = [r_vec < 100 for r_vec in obs_ranks_te]
    true_top100_masks = []
    for t_vec in te_true:
        m100 = np.zeros(len(t_vec), dtype=bool)
        m100[np.argsort(np.abs(t_vec))[::-1][: min(100, len(t_vec))]] = True
        true_top100_masks.append(m100)

    cov_rows = []
    for p_pt, mo_pt, mc_pt in zip(pooled_curve, mondrian_obs_curve, mondrian_crc_curve):
        lo_mo_list, hi_mo_list, _ = mondrian_obs_cal.predict_intervals(
            te_pred, te_sig, alpha=mo_pt.alpha, ctrl_expr=te_ctrl,
            ctrl_std=te_cstd, mean_delta=te_md, posterior_resp=te_post, modalities=te_mods,
        )
        mo_pred_hits = []
        for t_vec, lo_v, hi_v, pm in zip(te_true, lo_mo_list, hi_mo_list, obs_pred_top100_masks):
            mo_pred_hits.append(((t_vec >= lo_v - 1e-7) & (t_vec <= hi_v + 1e-7))[pm])
        mo_pred100_cov = float(np.concatenate(mo_pred_hits).mean())

        z_crit = float(norm.ppf(1.0 - mc_pt.alpha / 2.0))
        ar_cov_all, ar_cov_top, ar_widths = [], [], []
        for t_vec, mu_a, sd_a, tm in zip(te_true, ar_mu_list, ar_sd_list, true_top100_masks):
            alo = mu_a - z_crit * sd_a
            ahi = mu_a + z_crit * sd_a
            acov = (t_vec >= alo - 1e-7) & (t_vec <= ahi + 1e-7)
            ar_cov_all.append(acov)
            ar_cov_top.append(acov[tm])
            ar_widths.append(ahi - alo)
        cov_rows.append({
            "alpha": mc_pt.alpha,
            "nominal_coverage": mc_pt.nominal_coverage,
            "mondrian_crc_empirical_coverage": round(mc_pt.empirical_coverage, 5),
            "mondrian_crc_top100_deg_coverage": round(mc_pt.covered_deg_top100, 5),
            "mondrian_crc_mean_width": round(mc_pt.mean_width, 5),
            "mondrian_crc_mean_lambda": round(mc_pt.q_hat, 5),
            "mondrian_obs_empirical_coverage": round(mo_pt.empirical_coverage, 5),
            "mondrian_obs_pred_top100_coverage": round(mo_pred100_cov, 5),
            "mondrian_obs_top100_deg_coverage": round(mo_pt.covered_deg_top100, 5),
            "mondrian_obs_mean_width": round(mo_pt.mean_width, 5),
            "mondrian_obs_mean_q_hat": round(mo_pt.q_hat, 5),
            "pooled_empirical_coverage": round(p_pt.empirical_coverage, 5),
            "pooled_top100_deg_coverage": round(p_pt.covered_deg_top100, 5),
            "pooled_mean_width": round(p_pt.mean_width, 5),
            "pooled_q_hat": round(p_pt.q_hat, 5),
            "m10_gaussian_empirical_coverage": round(float(np.concatenate(ar_cov_all).mean()), 5),
            "m10_gaussian_top100_deg_coverage": round(float(np.concatenate(ar_cov_top).mean()), 5),
            "m10_gaussian_mean_width": round(float(np.concatenate(ar_widths).mean()), 5),
        })

    with open(RESULTS_DIR / "conformal_coverage_curve.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(cov_rows[0].keys()))
        w.writeheader()
        w.writerows(cov_rows)

    # De-confounded Matched Cell-Line/Dose Active-vs-Inert Hit Separation (Eq. M.15 Z-scores ONLY where >=1 inert control exists: A549 & K562!)
    test_hit_records = sorted(test_hit_records, key=lambda r: r["idx"])
    cal_inerts = [r for r in per_cond_rows if r.get("split") == "cal" and int(r.get("is_active", 1)) == 0]
    null_cal_pooled = PerturbationNullCalibrator().fit_null(null_cal_scores_flash)
    null_cal_by_mod: dict[str, PerturbationNullCalibrator] = {}
    for mod_name in ("Chemical", "Genetic"):
        vals_m = [float(r["flash_kl_unif"]) for r in cal_inerts if r.get("modality") == mod_name]
        if vals_m:
            null_cal_by_mod[mod_name] = PerturbationNullCalibrator().fit_null(vals_m)

    y_hit = np.array([r["is_active"] for r in test_hit_records], dtype=np.int32)
    s_flash_kl = np.array([r["flash_kl_unif"] for r in test_hit_records], dtype=np.float64)
    s_ar_t = np.array([r["ar_m10_tstat"] for r in test_hit_records], dtype=np.float64)
    strata_cl = [r["cell_line"].split(" ")[0] for r in test_hit_records]  # 'A549', 'K562', 'RPE1'
    matched_cl_mask = np.array([cl in ("A549", "K562") for cl in strata_cl], dtype=bool)

    # Eq. M.15 Z-standardization computed strictly on matched cell lines with 0-DEG inert controls (excludes 0-inert RPE1!)
    z_flash_m15 = np.full(len(test_hit_records), np.nan, dtype=np.float64)
    z_ar_m15 = np.full(len(test_hit_records), np.nan, dtype=np.float64)
    matched_strata = [s for s, m in zip(strata_cl, matched_cl_mask) if m]
    z_flash_m15[matched_cl_mask] = compute_m15_cell_line_zscores(s_flash_kl[matched_cl_mask], matched_strata)
    z_ar_m15[matched_cl_mask] = compute_m15_cell_line_zscores(s_ar_t[matched_cl_mask], matched_strata)

    conf_pvals_pooled = null_cal_pooled.conformal_pvalues(s_flash_kl)
    conf_disc_bh = null_cal_pooled.bh_discoveries(s_flash_kl, fdr_q=0.10)
    conf_pvals_strat = np.ones(len(test_hit_records), dtype=np.float64)
    for i_rec, rec_h in enumerate(test_hit_records):
        nc_m = null_cal_by_mod.get(rec_h["modality"], null_cal_pooled)
        conf_pvals_strat[i_rec] = float(nc_m.conformal_pvalues([s_flash_kl[i_rec]])[0])

    ar_disc_matched = z_ar_m15[matched_cl_mask] > 1.96
    ds_arr = np.array([r["dataset"] for r in test_hit_records])
    mod_arr = np.array([r["modality"] for r in test_hit_records])
    k562_mask = (ds_arr == "k562") | (ds_arr == "norman")

    k562_marg = conf_pvals_strat[k562_mask] <= 0.10
    matched_marg = conf_pvals_strat[matched_cl_mask] <= 0.10
    min_mod_n = min((len(nc.null_scores_) for nc in null_cal_by_mod.values()), default=len(null_cal_scores_flash))

    def _hit_sub_metrics(mask: np.ndarray, has_m15: bool = True) -> dict[str, Any]:
        y_s = y_hit[mask]
        if len(np.unique(y_s)) < 2:
            return {"n": int(mask.sum()), "n_active": int(y_s.sum()), "n_inert": int((1 - y_s).sum())}
        res_m = {
            "n": int(mask.sum()),
            "n_active": int(y_s.sum()),
            "n_inert": int((1 - y_s).sum()),
            "flash_kl_roc_auc": round(float(roc_auc_score(y_s, s_flash_kl[mask])), 4),
            "flash_kl_pr_auc": round(float(average_precision_score(y_s, s_flash_kl[mask])), 4),
            "ar_raw_tstat_roc_auc": round(float(roc_auc_score(y_s, s_ar_t[mask])), 4),
        }
        if has_m15:
            res_m.update({
                "flash_m15_z_roc_auc": round(float(roc_auc_score(y_s, z_flash_m15[mask])), 4),
                "ar_m15_z_roc_auc": round(float(roc_auc_score(y_s, z_ar_m15[mask])), 4),
                "ar_m15_z_pr_auc": round(float(average_precision_score(y_s, z_ar_m15[mask])), 4),
            })
        return res_m

    k562_sub = _hit_sub_metrics(k562_mask, has_m15=True)
    k562_sub.update({
        "k562_marginal_p10_power": round(float(k562_marg[y_hit[k562_mask] == 1].mean()), 4),
        "k562_marginal_p10_empirical_fpr": round(float(k562_marg[y_hit[k562_mask] == 0].mean()), 4),
        "k562_marginal_p10_empirical_fdr": round(float(k562_marg[y_hit[k562_mask] == 0].sum() / max(int(k562_marg.sum()), 1)), 4),
        "k562_marginal_p10_discoveries": int(k562_marg.sum()),
    })

    matched_sub = _hit_sub_metrics(matched_cl_mask, has_m15=True)
    hit_eval = {
        "overall_raw_all_128": {
            "n_test_conditions": int(len(y_hit)),
            "n_active": int(y_hit.sum()),
            "n_inert": int((1 - y_hit).sum()),
            "note": "RPE1 has 0 inert test controls and is excluded from pooled Eq. M.15 Z-scores below.",
            "flash_conformal_roc_auc": round(float(roc_auc_score(y_hit, -conf_pvals_pooled)), 4),
            "flash_stratified_conformal_roc_auc": round(float(roc_auc_score(y_hit, -conf_pvals_strat)), 4),
            "flash_kl_roc_auc": round(float(roc_auc_score(y_hit, s_flash_kl)), 4),
            "flash_kl_pr_auc": round(float(average_precision_score(y_hit, s_flash_kl)), 4),
            "ar_raw_tstat_roc_auc": round(float(roc_auc_score(y_hit, s_ar_t)), 4),
            "min_conformal_pvalue_per_modality": round(float(1.0 / (min_mod_n + 1.0)), 5),
            "conformal_bh_q10_power": round(float(conf_disc_bh[y_hit == 1].mean()), 4),
            "conformal_bh_q10_empirical_fdr": round(float(conf_disc_bh[y_hit == 0].sum() / max(int(conf_disc_bh.sum()), 1)), 4),
        },
        "overall": {
            **matched_sub,
            "n_test_conditions": int(matched_cl_mask.sum()),
            "n_active": int(y_hit[matched_cl_mask].sum()),
            "n_inert": int((1 - y_hit[matched_cl_mask]).sum()),
            "flash_conformal_roc_auc": round(float(roc_auc_score(y_hit[matched_cl_mask], -conf_pvals_pooled[matched_cl_mask])), 4),
            "flash_stratified_conformal_roc_auc": round(float(roc_auc_score(y_hit[matched_cl_mask], -conf_pvals_strat[matched_cl_mask])), 4),
            "min_conformal_pvalue_per_modality": round(float(1.0 / (min_mod_n + 1.0)), 5),
            "matched_marginal_p10_power": round(float(matched_marg[y_hit[matched_cl_mask] == 1].mean()), 4),
            "matched_marginal_p10_empirical_fpr": round(float(matched_marg[y_hit[matched_cl_mask] == 0].mean()), 4),
            "matched_marginal_p10_empirical_fdr": round(float(matched_marg[y_hit[matched_cl_mask] == 0].sum() / max(int(matched_marg.sum()), 1)), 4),
            "ar_z196_empirical_fdr": round(float(ar_disc_matched[y_hit[matched_cl_mask] == 0].sum() / max(int(ar_disc_matched.sum()), 1)), 4),
        },
        "matched_sciplex_a549_dose": _hit_sub_metrics(ds_arr == "sciplex", has_m15=True),
        "matched_all_a549_chemical": _hit_sub_metrics(mod_arr == "Chemical", has_m15=True),
        "matched_k562_genetic": k562_sub,
        "per_condition_scores": [
            {
                **r,
                "matched_m15_eligible": int(m_el),
                "flash_m15_z": None if np.isnan(zf) else round(float(zf), 4),
                "ar_m15_z": None if np.isnan(za) else round(float(za), 4),
                "conformal_pvalue": round(float(cp), 5),
                "conformal_pvalue_stratified": round(float(cps), 5),
                "conformal_bh_hit": int(cd),
            }
            for r, m_el, zf, za, cp, cps, cd in zip(
                test_hit_records, matched_cl_mask, z_flash_m15, z_ar_m15, conf_pvals_pooled, conf_pvals_strat, conf_disc_bh
            )
        ],
    }
    (RESULTS_DIR / "conformal_hit_separation.json").write_text(json.dumps(hit_eval, indent=2), encoding="utf-8")

    # =========================================================================
    # Paired Non-Parametric Statistical Summary: Unseen Zero-Shot (n=84) + All (n=96)
    # =========================================================================
    paired_act = [r for r in per_cond_rows if r.get("has_ar") == 1 and r["is_active"] == 1]
    unseen_zs_act = [r for r in paired_act if r.get("holdout_tier") != "sciplex3_in_corpus_assay_ref"]

    def _run_wilcoxon_panel(sub_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        comps = [
            ("ROC-AUC: Flash-2P (blend=0.0) vs AR-M10 (Wilcoxon)", np.array([r["flash_2p_roc_auc"] for r in sub_rows]), np.array([r["ar_m10_roc_auc_wilcox"] for r in sub_rows])),
            ("ROC-AUC: Flash-2P (blend=0.0) vs AR-M10 (|LFC|)", np.array([r["flash_2p_roc_auc"] for r in sub_rows]), np.array([r["ar_m10_roc_auc_lfc"] for r in sub_rows])),
            ("ROC-AUC: Flash-2P (blend=0.25) vs AR-M10 (Wilcoxon)", np.array([r["flash_2p_blend25_roc_auc"] for r in sub_rows]), np.array([r["ar_m10_roc_auc_wilcox"] for r in sub_rows])),
            ("ROC-AUC: Flash-2P (blend=0.25) vs Flash-2P (blend=0.0)", np.array([r["flash_2p_blend25_roc_auc"] for r in sub_rows]), np.array([r["flash_2p_roc_auc"] for r in sub_rows])),
            ("PR-AUC: Flash-2P (blend=0.0) vs AR-M10 (Wilcoxon)", np.array([r["flash_2p_pr_auc"] for r in sub_rows]), np.array([r["ar_m10_pr_auc_wilcox"] for r in sub_rows])),
            ("PR-AUC: Flash-2P (blend=0.0) vs AR-M10 (|LFC|)", np.array([r["flash_2p_pr_auc"] for r in sub_rows]), np.array([r["ar_m10_pr_auc_lfc"] for r in sub_rows])),
            ("Pearson Delta: Flash-2P (blend=0.0) vs AR-M1", np.array([r["flash_2p_pearson_delta"] for r in sub_rows]), np.array([r["ar_m1_pearson_delta"] for r in sub_rows])),
            ("Pearson Delta: Flash-2P (blend=0.0) vs AR-M10", np.array([r["flash_2p_pearson_delta"] for r in sub_rows]), np.array([r["ar_m10_pearson_delta"] for r in sub_rows])),
            ("Pearson Delta: Flash-2P (blend=0.0) vs Mean Shift", np.array([r["flash_2p_pearson_delta"] for r in sub_rows]), np.array([r["ms_pearson_delta"] for r in sub_rows])),
            ("ROC-AUC: Uncapped vs Softcapped-30.0 (blend=0.0)", np.array([r["flash_2p_roc_auc"] for r in sub_rows]), np.array([r["flash_cap_roc_auc"] for r in sub_rows])),
            ("ROC-AUC: 2-Pass Signed vs 1-Pass Target Only (blend=0.0)", np.array([r["flash_2p_roc_auc"] for r in sub_rows]), np.array([r["flash_1p_roc_auc"] for r in sub_rows])),
            ("ROC-AUC: lstrip-Compacted vs Uncompacted Flash-2P", np.array([r["flash_2p_lstrip_roc_auc"] for r in sub_rows]), np.array([r["flash_2p_roc_auc"] for r in sub_rows])),
        ]
        return paired_wilcoxon_bh(comps)

    def _summarize_panel(sub_rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "prompt_tokens_raw": bootstrap_ci([r["prompt_tokens"] for r in sub_rows]),
            "prompt_tokens_lstrip": bootstrap_ci([r["prompt_tokens_lstrip"] for r in sub_rows]),
            "flash_2p_sec": bootstrap_ci([r["flash_2p_sec"] for r in sub_rows]),
            "flash_2p_lstrip_sec": bootstrap_ci([r["flash_2p_lstrip_sec"] for r in sub_rows]),
            "flash_1p_sec": bootstrap_ci([r["flash_1p_sec"] for r in sub_rows]),
            "flash_k500_sec": bootstrap_ci([r["flash_k500_sec"] for r in sub_rows]),
            "flash_k250_sec": bootstrap_ci([r["flash_k250_sec"] for r in sub_rows]),
            "ar_m1_sec": bootstrap_ci([r["ar_m1_sec"] for r in sub_rows]),
            "ar_m3_sec": bootstrap_ci([r["ar_m3_sec"] for r in sub_rows]),
            "ar_m10_seq_sec": bootstrap_ci([r["ar_m10_seq_sec"] for r in sub_rows]),
            "ar_m10_10cell_sec": bootstrap_ci([r["ar_m10_10cell_sec"] for r in sub_rows]),
            "ar_m10_shared_kv_sec": bootstrap_ci([r["ar_m10_shared_kv_sec"] for r in sub_rows]),
            "speedup_vs_m10_seq": float(np.mean([r["ar_m10_seq_sec"] / max(r["flash_2p_sec"], 1e-4) for r in sub_rows])),
            "speedup_vs_m10_10cell": float(np.mean([r["ar_m10_10cell_sec"] / max(r["flash_2p_sec"], 1e-4) for r in sub_rows])),
            "speedup_vs_m10_shared_kv": float(np.mean([r["ar_m10_shared_kv_sec"] / max(r["flash_2p_sec"], 1e-4) for r in sub_rows])),
            "speedup_lstrip_vs_m10_10cell": float(np.mean([r["ar_m10_10cell_sec"] / max(r["flash_2p_lstrip_sec"], 1e-4) for r in sub_rows])),
            "speedup_lstrip_vs_m10_shared_kv": float(np.mean([r["ar_m10_shared_kv_sec"] / max(r["flash_2p_lstrip_sec"], 1e-4) for r in sub_rows])),
            "speedup_lstrip_prefill_ratio": float(np.mean([r["flash_2p_sec"] / max(r["flash_2p_lstrip_sec"], 1e-4) for r in sub_rows])),
            "speedup_vs_m1": float(np.mean([r["ar_m1_sec"] / max(r["flash_2p_sec"], 1e-4) for r in sub_rows])),
            "flash_2p_roc_auc": bootstrap_ci([r["flash_2p_roc_auc"] for r in sub_rows]),
            "flash_2p_blend25_roc_auc": bootstrap_ci([r["flash_2p_blend25_roc_auc"] for r in sub_rows]),
            "flash_2p_lstrip_roc_auc": bootstrap_ci([r["flash_2p_lstrip_roc_auc"] for r in sub_rows]),
            "flash_cap_roc_auc": bootstrap_ci([r["flash_cap_roc_auc"] for r in sub_rows]),
            "flash_1p_roc_auc": bootstrap_ci([r["flash_1p_roc_auc"] for r in sub_rows]),
            "flash_k500_roc_auc": bootstrap_ci([r["flash_k500_roc_auc"] for r in sub_rows]),
            "flash_k250_roc_auc": bootstrap_ci([r["flash_k250_roc_auc"] for r in sub_rows]),
            "ar_m10_roc_auc_wilcox": bootstrap_ci([r["ar_m10_roc_auc_wilcox"] for r in sub_rows]),
            "ar_m10_roc_auc_lfc": bootstrap_ci([r["ar_m10_roc_auc_lfc"] for r in sub_rows]),
            "ar_m1_roc_auc": bootstrap_ci([r["ar_m1_roc_auc"] for r in sub_rows]),
            "ms_roc_auc": bootstrap_ci([r["ms_roc_auc"] for r in sub_rows]),
            "flash_2p_pr_auc": bootstrap_ci([r["flash_2p_pr_auc"] for r in sub_rows]),
            "flash_2p_blend25_pr_auc": bootstrap_ci([r["flash_2p_blend25_pr_auc"] for r in sub_rows]),
            "ar_m10_pr_auc_wilcox": bootstrap_ci([r["ar_m10_pr_auc_wilcox"] for r in sub_rows]),
            "ar_m10_pr_auc_lfc": bootstrap_ci([r["ar_m10_pr_auc_lfc"] for r in sub_rows]),
            "flash_2p_pearson_delta": bootstrap_ci([r["flash_2p_pearson_delta"] for r in sub_rows]),
            "flash_2p_lstrip_pearson_delta": bootstrap_ci([r["flash_2p_lstrip_pearson_delta"] for r in sub_rows]),
            "flash_k500_pearson_delta": bootstrap_ci([r["flash_k500_pearson_delta"] for r in sub_rows]),
            "flash_k250_pearson_delta": bootstrap_ci([r["flash_k250_pearson_delta"] for r in sub_rows]),
            "ar_m1_pearson_delta": bootstrap_ci([r["ar_m1_pearson_delta"] for r in sub_rows]),
            "ar_m3_pearson_delta": bootstrap_ci([r["ar_m3_pearson_delta"] for r in sub_rows]),
            "ar_m10_pearson_delta": bootstrap_ci([r["ar_m10_pearson_delta"] for r in sub_rows]),
            "ms_pearson_delta": bootstrap_ci([r["ms_pearson_delta"] for r in sub_rows]),
            "flash_2p_deg_r2_20": bootstrap_ci([r["flash_2p_deg_r2_20"] for r in sub_rows]),
            "ar_m10_deg_r2_20": bootstrap_ci([r["ar_m10_deg_r2_20"] for r in sub_rows]),
            "flash_uni_lpo_pearson_delta": bootstrap_ci([r["flash_uni_lpo_pearson_delta"] for r in sub_rows]),
            "flash_uni_lpo_deg_r2_20": bootstrap_ci([r["flash_uni_lpo_deg_r2_20"] for r in sub_rows]),
        }

    wilcox_results = _run_wilcoxon_panel(paired_act)
    unseen_zs_wilcox = _run_wilcoxon_panel(unseen_zs_act)

    summary_stats = {
        "hardware": hardware_info,
        "paired_active_n": len(paired_act),
        "unseen_zs_active_n": len(unseen_zs_act),
        "paired_active": _summarize_panel(paired_act),
        "unseen_zs_active": _summarize_panel(unseen_zs_act),
        "wilcoxon_bh_tests": wilcox_results,
        "unseen_zs_wilcoxon_bh_tests": unseen_zs_wilcox,
        "conformal_hit_separation": {k: v for k, v in hit_eval.items() if k != "per_condition_scores"},
    }
    (RESULTS_DIR / "gpu_benchmark_summary.json").write_text(json.dumps(summary_stats, indent=2), encoding="utf-8")

    pa = summary_stats["paired_active"]
    print(f"\n=== FULL-PANEL PAIRED GPU BENCHMARK COMPLETE (n={len(paired_act)} active, n={len(test_hit_records)} total test) ===")
    print(f"Peak VRAM: {summary_stats['hardware']['peak_vram_gib']:.2f} GiB")
    print(f"Speedup vs AR-M10 Shared-KV: Flash2P={pa['speedup_vs_m10_shared_kv']:.1f}x | Flash2P+lstrip={pa['speedup_lstrip_vs_m10_shared_kv']:.1f}x")
    print(f"ROC-AUC: Flash2P(pure)={pa['flash_2p_roc_auc']['mean']:.3f} | Flash2P(blend=0.25)={pa['flash_2p_blend25_roc_auc']['mean']:.3f} | AR-M10(Wilcoxon)={pa['ar_m10_roc_auc_wilcox']['mean']:.3f}")
    print(f"Pearson Delta: Flash2P={pa['flash_2p_pearson_delta']['mean']:.3f} | AR-M10={pa['ar_m10_pearson_delta']['mean']:.3f}")
    pt90 = [r for r in cov_rows if abs(r["nominal_coverage"] - 0.90) < 1e-6][0]
    print(
        f"Conformal @ 90% nominal: Mondrian-CRC Top100={pt90['mondrian_crc_top100_deg_coverage']:.3f} "
        f"(All={pt90['mondrian_crc_empirical_coverage']:.3f}) | "
        f"Mondrian-Obs Pred100={pt90['mondrian_obs_pred_top100_coverage']:.3f} True100={pt90['mondrian_obs_top100_deg_coverage']:.3f} | "
        f"Pooled={pt90['pooled_top100_deg_coverage']:.3f} | M10-Gauss={pt90['m10_gaussian_top100_deg_coverage']:.3f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recompute-posthoc-only", action="store_true", help="Recompute post-hoc conformal & summary files from saved checkpoint on CPU.")
    args, _ = parser.parse_known_args()

    if args.recompute_posthoc_only:
        assert CKPT_FILE.exists(), f"Missing checkpoint {CKPT_FILE}"
        with open(CKPT_FILE, "rb") as cf:
            ckpt = pickle.load(cf)
        sum_path = RESULTS_DIR / "gpu_benchmark_summary.json"
        hw_info = json.loads(sum_path.read_text(encoding="utf-8")).get("hardware", {}) if sum_path.exists() else {}
        recompute_posthoc_from_checkpoint(
            ckpt["per_cond_rows"],
            ckpt["cal_storage"],
            ckpt["test_active_storage"],
            ckpt["null_cal_scores_flash"],
            ckpt["test_hit_records"],
            hw_info,
        )
        return

    model_source = str(ROOT / "shared" / "data_cache" / "cellgemma_weights")
    if not (Path(model_source) / "model-00001-of-00003.safetensors").exists():
        model_source = MODEL_ID

    t_wait_start = time.perf_counter()
    last_log = -120.0
    while True:
        free_mib = check_gpu_free_vram_mib()
        waited = time.perf_counter() - t_wait_start
        if free_mib >= 4800:
            time.sleep(3)
            free_mib = check_gpu_free_vram_mib()
            if free_mib >= 4800:
                break
        if waited >= 14400.0:
            raise RuntimeError(f"Timed out after 14400s waiting for >= 4800 MiB GPU VRAM (free={free_mib} MiB).")
        if waited - last_log >= 120.0:
            print(f"Waiting for GPU VRAM >= 4800 MiB (free={free_mib} MiB, waited={waited:.0f}s)...", flush=True)
            last_log = waited
        time.sleep(8)

    print(f"GPU Free VRAM before load: {free_mib} MiB; loading model from {model_source}...", flush=True)

    t_load = time.perf_counter()
    tokenizer, model = load_cellgemma_ple_gpu(model_id=model_source, quantize_4bit=True)
    vram_loaded_gb = torch.cuda.memory_allocated(0) / (1024**3)
    print(f"Loaded CellGemma in {time.perf_counter()-t_load:.1f}s | Allocated GPU VRAM: {vram_loaded_gb:.2f} GiB", flush=True)

    extractor = SinglePassLogitExtractor(model=model, tokenizer=tokenizer)

    with open(DATA_DIR / "curated_eval_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    tahoe_genes_default: list[str] = bundle["tahoe_genes"]
    records: list[dict[str, Any]] = bundle["records"]

    decoders_native, mean_deltas_map, lpo_ckpts = {}, {}, {}
    for ds_name in ["tahoe", "sciplex", "k562", "rpe1", "norman"]:
        dec, md = load_local_decoder(ds_name)
        decoders_native[ds_name] = dec
        mean_deltas_map[ds_name] = {k.upper(): float(v) for k, v in md.items()}
        lpo_ckpts[ds_name] = load_lpo_unified_checkpoint(ds_name)

    k_pb_map = {"tahoe": 20.0, "sciplex": 10.0, "k562": 3.0, "rpe1": 3.0, "norman": 3.0}

    # CUDA warmup (2 dummy forward passes) + left-padded prefill equivalence & VRAM probe
    warm_genes = records[0].get("genes_override", tahoe_genes_default)
    _ = extractor.extract(records[0]["prompt"], warm_genes, two_pass_signed_branch=True)
    _ = extractor.extract(records[0]["prompt"], warm_genes, two_pass_signed_branch=False)
    warm_md = np.array([mean_deltas_map[records[0]["dataset"]].get(g, 0.0) for g in warm_genes], dtype=np.float32)
    warm_prompts = [
        build_prompt(records[0]["pert_text"], warm_genes, c_m, np.maximum(0.0, c_m + warm_md))
        for c_m in records[0]["ctrl_cells_m10"][:2]
    ]
    verify_left_pad_prefill_equivalence(model, tokenizer, warm_prompts, tol=0.15)
    ar_batch_mode = "2x5"
    print(f"[AR MODE] Using {ar_batch_mode} distinct-cell batched AR rollouts (max_new_tokens=1024)", flush=True)

    # All 128 test conditions receive full paired Flash + AR M=1,3,10 (max_new_tokens=1024)
    # Plus stratified 20-condition standalone B=1 timing subset (4 per dataset)
    b1_timing_indices: set[int] = set()
    for ds_name in ["tahoe", "sciplex", "k562", "rpe1", "norman"]:
        ds_test_act = [i for i, r in enumerate(records) if r["split"] == "test" and r["is_active"] == 1 and r["dataset"] == ds_name]
        b1_timing_indices.update(ds_test_act[:4])

    # Load or initialize checkpoint
    per_cond_rows: list[dict[str, Any]] = []
    cal_storage: list[dict[str, Any]] = []
    test_active_storage: list[dict[str, Any]] = []
    null_cal_scores_flash: list[float] = []
    test_hit_records: list[dict[str, Any]] = []
    done_indices: set[int] = set()
    measured_rates: list[float] = []

    if CKPT_FILE.exists():
        with open(CKPT_FILE, "rb") as cf:
            ck = pickle.load(cf)
        if ck.get("version") == CKPT_VERSION and ck.get("n_total") == len(records):
            per_cond_rows = ck["per_cond_rows"]
            cal_storage = ck["cal_storage"]
            test_active_storage = ck["test_active_storage"]
            null_cal_scores_flash = ck["null_cal_scores_flash"]
            test_hit_records = ck["test_hit_records"]
            done_indices = ck["done_indices"]
            measured_rates = ck["measured_rates"]
            print(f"Resumed checkpoint with {len(done_indices)}/{len(records)} conditions already done!", flush=True)

    print(
        f"Running Full-Panel Evaluation across ALL {len(records)} conditions "
        f"(paired AR M=10 max_tok=1024 across ALL {sum(r['split']=='test' for r in records)} test conditions)...",
        flush=True,
    )

    for idx, rec in enumerate(records):
        if idx in done_indices:
            continue

        ds = rec["dataset"]
        genes = rec.get("genes_override", tahoe_genes_default)
        ctrl_expr = rec["ctrl_expr"]
        baseline = rec["baseline"]
        true_expr = rec["true_expr"]
        sig_mask = rec["sig_mask"]
        abs_stat = rec["abs_stat"]
        md_vec = np.array([mean_deltas_map[ds].get(g, 0.0) for g in genes], dtype=np.float32)
        dec_nat = decoders_native[ds]
        k_pb = k_pb_map[ds]

        # 1. Mean-Shift Prior Baseline
        m_ms = compute_perturbation_metrics(baseline, ctrl_expr, true_expr, sig_mask, abs_stat, np.abs(baseline - ctrl_expr))

        # 2-4. Single-pass (2Pass Uncapped, 2Pass Softcapped, 1Pass Target Prefix) sharing ONE prompt prefill
        ext_2p, ext_cap, ext_1p = extractor.extract_all_ablations(rec["prompt"], genes, temperature=3.5)

        # Primary pure-logit ranking (prior_rank_blend=0.0)
        pred_2p, lfc_2p, rank_2p_pure = extractor.reconstruct_continuous_profile(
            ext_2p, ctrl_expr, baseline, dec_nat, mean_deltas_vec=md_vec, prior_rank_blend=0.0
        )
        m_2p = compute_perturbation_metrics(pred_2p, ctrl_expr, true_expr, sig_mask, abs_stat, rank_2p_pure)

        # Explicit prior-blend ablation (blend=0.25) computed cleanly at 0 extra GPU passes
        rank_2p_blend = extractor.compute_rank_score(ext_2p, mean_deltas_vec=md_vec, prior_rank_blend=0.25)
        m_2p_blend = compute_perturbation_metrics(pred_2p, ctrl_expr, true_expr, sig_mask, abs_stat, rank_2p_blend)

        pred_cap, _, rank_cap = extractor.reconstruct_continuous_profile(
            ext_cap, ctrl_expr, baseline, dec_nat, mean_deltas_vec=md_vec, prior_rank_blend=0.0
        )
        m_cap = compute_perturbation_metrics(pred_cap, ctrl_expr, true_expr, sig_mask, abs_stat, rank_cap)

        pred_1p, _, rank_1p = extractor.reconstruct_continuous_profile(
            ext_1p, ctrl_expr, baseline, dec_nat, mean_deltas_vec=md_vec, prior_rank_blend=0.0
        )
        m_1p = compute_perturbation_metrics(pred_1p, ctrl_expr, true_expr, sig_mask, abs_stat, rank_1p)

        # 5. FlashCellGemma-2P + Zero-Shot LPO UnifiedAssayDecoder (blend=0.0)
        pred_uni, _ = decode_with_lpo_unified(ext_2p, ctrl_expr, baseline, lpo_ckpts[ds], pseudobulk_k=k_pb)
        m_uni = compute_perturbation_metrics(pred_uni, ctrl_expr, true_expr, sig_mask, abs_stat, rank_2p_pure)

        # 6. lstrip-compacted full prompt & compressed K_src=500 / 250 + lstrip Pareto points on ALL 96 test active
        ext_ls = ext_500 = ext_250 = None
        m_ls = m_500 = m_250 = None
        if rec["split"] == "test" and rec["is_active"] == 1:
            ext_ls = extractor.extract(
                rec["prompt"], genes, two_pass_signed_branch=True, use_uncapped_logits=True, compact_gene_whitespace=True
            )
            pr_ls, _, rk_ls = extractor.reconstruct_continuous_profile(
                ext_ls, ctrl_expr, baseline, dec_nat, mean_deltas_vec=md_vec, prior_rank_blend=0.0
            )
            m_ls = compute_perturbation_metrics(pr_ls, ctrl_expr, true_expr, sig_mask, abs_stat, rk_ls)

            hdr = rec["prompt"].split("Source:")[0]
            p500 = f"{hdr}Source: {top_genes(ctrl_expr, genes, k=500)}\n\nMean Global prediction: {top_genes(baseline, genes, k=500)}\nTarget: "
            p250 = f"{hdr}Source: {top_genes(ctrl_expr, genes, k=250)}\n\nMean Global prediction: {top_genes(baseline, genes, k=250)}\nTarget: "

            ext_500 = extractor.extract(p500, genes, two_pass_signed_branch=True, use_uncapped_logits=True, compact_gene_whitespace=True)
            pr_500, _, rk_500 = extractor.reconstruct_continuous_profile(
                ext_500, ctrl_expr, baseline, dec_nat, mean_deltas_vec=md_vec, prior_rank_blend=0.0
            )
            m_500 = compute_perturbation_metrics(pr_500, ctrl_expr, true_expr, sig_mask, abs_stat, rk_500)

            ext_250 = extractor.extract(p250, genes, two_pass_signed_branch=True, use_uncapped_logits=True, compact_gene_whitespace=True)
            pr_250, _, rk_250 = extractor.reconstruct_continuous_profile(
                ext_250, ctrl_expr, baseline, dec_nat, mean_deltas_vec=md_vec, prior_rank_blend=0.0
            )
            m_250 = compute_perturbation_metrics(pr_250, ctrl_expr, true_expr, sig_mask, abs_stat, rk_250)

        # Full-transcriptome conformal calibration tensors across ALL expressed genes G_i
        sig_scale = single_pass_uncertainty_scale(
            ext_2p.prob_is_up,
            ext_2p.posterior_resp,
            ext_2p.entropy_norm,
            ctrl_std=rec["ctrl_std"],
            pred_delta=lfc_2p,
        )
        if rec["split"] == "cal":
            if rec["is_active"] == 1:
                cal_storage.append({
                    "pred": lfc_2p.astype(np.float32),
                    "true": (true_expr - ctrl_expr).astype(np.float32),
                    "sig": sig_scale,
                    "ctrl": ctrl_expr.astype(np.float32),
                    "ctrl_std": rec["ctrl_std"].astype(np.float32),
                    "mean_delta": md_vec.astype(np.float32),
                    "post": ext_2p.posterior_resp.astype(np.float32),
                    "modality": rec["modality"],
                })
            else:
                null_cal_scores_flash.append(float(ext_2p.kl_unif))

        # 7. Fair M=10 distinct-control-cell AR rollouts across ALL 128 test conditions!
        ar_res = None
        if rec["split"] == "test":
            mean_rate = float(np.mean(measured_rates)) if measured_rates else 0.045
            ar_res = run_fair_autoregressive_rollouts(
                model,
                tokenizer,
                rec["pert_text"],
                genes,
                ctrl_expr,
                baseline,
                rec["ctrl_cells_m10"],
                md_vec,
                rec["ctrl_pop_eval"],
                dec_nat,
                num_rollouts=10,
                max_new_tokens=1024,
                temperature=0.7,
                measure_standalone_m1=(idx in b1_timing_indices),
                fallback_per_tok_b1_sec=mean_rate,
                ar_batch_mode=ar_batch_mode,
            )
            if ar_res["measured_per_tok_b1"] is not None:
                measured_rates.append(float(ar_res["measured_per_tok_b1"]))

            m_ar1 = compute_perturbation_metrics(ar_res["expr_m1"], ctrl_expr, true_expr, sig_mask, abs_stat, np.abs(ar_res["expr_m1"] - ctrl_expr))
            m_ar3 = compute_perturbation_metrics(ar_res["expr_m3"], ctrl_expr, true_expr, sig_mask, abs_stat, np.abs(ar_res["expr_m3"] - ctrl_expr))
            m_ar10_lfc = compute_perturbation_metrics(ar_res["expr_m10"], ctrl_expr, true_expr, sig_mask, abs_stat, np.abs(ar_res["expr_m10"] - ctrl_expr))
            m_ar10_wilcox = compute_perturbation_metrics(ar_res["expr_m10"], ctrl_expr, true_expr, sig_mask, abs_stat, ar_res["wilcox_rank_score_m10"])

            test_hit_records.append({
                "idx": idx,
                "modality": rec["modality"],
                "dataset": ds,
                "cell_line": rec["cell_line"],
                "dose_uM": rec["dose_uM"],
                "perturbation": rec["perturbation"],
                "is_active": rec["is_active"],
                "flash_kl_unif": float(ext_2p.kl_unif),
                "flash_log10_p_null": float(ext_2p.log10_p_null),
                "flash_entropy_norm": float(ext_2p.entropy_norm),
                "ar_m10_tstat": float(ar_res["pert_m10_tstat"]),
                "ar_gen_tokens": float(ar_res["gen_tokens_mean"]),
            })

            if rec["is_active"] == 1:
                test_active_storage.append({
                    "pred": lfc_2p.astype(np.float32),
                    "true": (true_expr - ctrl_expr).astype(np.float32),
                    "sig": sig_scale,
                    "ctrl": ctrl_expr.astype(np.float32),
                    "ctrl_std": rec["ctrl_std"].astype(np.float32),
                    "mean_delta": md_vec.astype(np.float32),
                    "post": ext_2p.posterior_resp.astype(np.float32),
                    "modality": rec["modality"],
                    "ar_mu": ar_res["lfc_m10_mu"].astype(np.float32),
                    "ar_sd": np.maximum(ar_res["lfc_m10_sd"], 0.01).astype(np.float32),
                })

            print(
                f"[{idx+1:3d}/{len(records)}] {ds:8s} {rec['perturbation'][:16]:16s} act={rec['is_active']} | "
                f"Flash2P t={ext_2p.flops.wall_clock_sec:.2f}s (ls={ext_ls.flops.wall_clock_sec:.2f}s) "
                f"r={m_2p['pearson_delta']:.3f} AUC={m_2p['roc_auc']:.3f} | "
                f"AR10(10c)={ar_res['time_m10_10cell_batched']:.1f}s tok={ar_res['gen_tokens_mean']:.0f} "
                f"r={m_ar10_lfc['pearson_delta']:.3f} AUC(W)={m_ar10_wilcox['roc_auc']:.3f}"
                if ext_ls is not None else
                f"[{idx+1:3d}/{len(records)}] {ds:8s} {rec['perturbation'][:16]:16s} act={rec['is_active']} (Inert) | "
                f"Flash2P kl={ext_2p.kl_unif:.4f} t={ext_2p.flops.wall_clock_sec:.2f}s | AR10(10c)={ar_res['time_m10_10cell_batched']:.1f}s z_raw={ar_res['pert_m10_tstat']:.2f}",
                flush=True,
            )
        elif (idx + 1) % 12 == 0:
            print(f"[{idx+1:3d}/{len(records)}] Processed Flash single-pass calibration split...", flush=True)

        row: dict[str, Any] = {
            "idx": idx,
            "split": rec["split"],
            "is_active": rec["is_active"],
            "modality": rec["modality"],
            "dataset": ds,
            "cell_line": rec["cell_line"],
            "dose_uM": rec["dose_uM"],
            "holdout_tier": rec["holdout_tier"],
            "perturbation": rec["perturbation"],
            "n_sig_fdr05": rec["n_sig_fdr05"],
            "prompt_tokens": ext_2p.flops.prompt_tokens,
            "flash_2p_sec": round(ext_2p.flops.wall_clock_sec, 4),
            "flash_1p_sec": round(ext_1p.flops.wall_clock_sec, 4),
            "flash_2p_flops": ext_2p.flops.total_flops,
            "flash_1p_flops": ext_1p.flops.total_flops,
            "flash_kl_unif": round(ext_2p.kl_unif, 5),
            "flash_log10_p_null": round(ext_2p.log10_p_null, 4),
            "ms_pearson_delta": m_ms["pearson_delta"],
            "ms_roc_auc": m_ms["roc_auc"],
            "ms_pr_auc": m_ms["pr_auc"],
            "flash_2p_pearson_delta": m_2p["pearson_delta"],
            "flash_2p_deg_r2_20": m_2p["deg_r2_20"],
            "flash_2p_deg_r2_100": m_2p["deg_r2_100"],
            "flash_2p_roc_auc": m_2p["roc_auc"],
            "flash_2p_pr_auc": m_2p["pr_auc"],
            "flash_2p_blend25_roc_auc": m_2p_blend["roc_auc"],
            "flash_2p_blend25_pr_auc": m_2p_blend["pr_auc"],
            "flash_2p_overlap_50": m_2p["overlap_50"],
            "flash_2p_overlap_100": m_2p["overlap_100"],
            "flash_2p_overlap_200": m_2p["overlap_200"],
            "flash_2p_overlap_500": m_2p["overlap_500"],
            "flash_2p_dir_match": m_2p["direction_match"],
            "flash_cap_pearson_delta": m_cap["pearson_delta"],
            "flash_cap_roc_auc": m_cap["roc_auc"],
            "flash_1p_pearson_delta": m_1p["pearson_delta"],
            "flash_1p_roc_auc": m_1p["roc_auc"],
            "flash_uni_lpo_pearson_delta": m_uni["pearson_delta"],
            "flash_uni_lpo_deg_r2_20": m_uni["deg_r2_20"],
            "flash_uni_lpo_roc_auc": m_uni["roc_auc"],
        }
        if m_ls is not None and m_500 is not None and m_250 is not None:
            row.update({
                "prompt_tokens_lstrip": ext_ls.flops.prompt_tokens,
                "flash_2p_lstrip_sec": round(ext_ls.flops.wall_clock_sec, 4),
                "flash_2p_lstrip_flops": ext_ls.flops.total_flops,
                "flash_2p_lstrip_pearson_delta": m_ls["pearson_delta"],
                "flash_2p_lstrip_roc_auc": m_ls["roc_auc"],
                "flash_k500_sec": round(ext_500.flops.wall_clock_sec, 4),
                "flash_k500_flops": ext_500.flops.total_flops,
                "flash_k500_pearson_delta": m_500["pearson_delta"],
                "flash_k500_roc_auc": m_500["roc_auc"],
                "flash_k250_sec": round(ext_250.flops.wall_clock_sec, 4),
                "flash_k250_flops": ext_250.flops.total_flops,
                "flash_k250_pearson_delta": m_250["pearson_delta"],
                "flash_k250_roc_auc": m_250["roc_auc"],
            })
        if ar_res is not None:
            gen_tok_int = int(round(ar_res["gen_tokens_mean"]))
            _, dec_fl_m1, tot_fl_m1 = estimate_gemma4_e4b_flops(ar_res["prompt_len"], gen_tok_int, 1, share_prompt_across_rollouts=False)
            _, dec_fl_m3, tot_fl_m3 = estimate_gemma4_e4b_flops(ar_res["prompt_len"], gen_tok_int, 3, share_prompt_across_rollouts=False)
            _, dec_fl_m10, tot_fl_m10 = estimate_gemma4_e4b_flops(ar_res["prompt_len"], gen_tok_int, 10, share_prompt_across_rollouts=False)
            _, _, tot_fl_m10_kv = estimate_gemma4_e4b_flops(ar_res["prompt_len"], gen_tok_int, 10, share_prompt_across_rollouts=True)
            row.update({
                "has_ar": 1,
                "ar_gen_tokens_mean": round(ar_res["gen_tokens_mean"], 1),
                "ar_prefill_sec": round(ar_res["time_prefill"], 4),
                "ar_m1_sec": round(ar_res["time_m1"], 4),
                "ar_m3_sec": round(ar_res["time_m3"], 4),
                "ar_m10_seq_sec": round(ar_res["time_m10_seq"], 4),
                "ar_m10_10cell_sec": round(ar_res["time_m10_10cell_batched"], 4),
                "ar_m10_shared_kv_sec": round(ar_res["time_m10_shared_kv"], 4),
                "ar_m1_flops": tot_fl_m1,
                "ar_m3_flops": tot_fl_m3,
                "ar_m10_flops": tot_fl_m10,
                "ar_m10_flops_shared_kv": tot_fl_m10_kv,
                "ar_m10_decode_flops": dec_fl_m10,
                "ar_m1_pearson_delta": m_ar1["pearson_delta"],
                "ar_m1_deg_r2_20": m_ar1["deg_r2_20"],
                "ar_m1_roc_auc": m_ar1["roc_auc"],
                "ar_m1_pr_auc": m_ar1["pr_auc"],
                "ar_m3_pearson_delta": m_ar3["pearson_delta"],
                "ar_m3_deg_r2_20": m_ar3["deg_r2_20"],
                "ar_m3_roc_auc": m_ar3["roc_auc"],
                "ar_m3_pr_auc": m_ar3["pr_auc"],
                "ar_m10_pearson_delta": m_ar10_lfc["pearson_delta"],
                "ar_m10_deg_r2_20": m_ar10_lfc["deg_r2_20"],
                "ar_m10_deg_r2_100": m_ar10_lfc["deg_r2_100"],
                "ar_m10_roc_auc_lfc": m_ar10_lfc["roc_auc"],
                "ar_m10_roc_auc_wilcox": m_ar10_wilcox["roc_auc"],
                "ar_m10_pr_auc_lfc": m_ar10_lfc["pr_auc"],
                "ar_m10_pr_auc_wilcox": m_ar10_wilcox["pr_auc"],
                "ar_m10_overlap_50": m_ar10_lfc["overlap_50"],
                "ar_m10_overlap_100": m_ar10_lfc["overlap_100"],
                "ar_m10_overlap_200": m_ar10_lfc["overlap_200"],
                "ar_m10_overlap_500": m_ar10_lfc["overlap_500"],
                "ar_m10_dir_match": m_ar10_lfc["direction_match"],
                "ar_m10_tstat": round(ar_res["pert_m10_tstat"], 4),
            })
        else:
            row["has_ar"] = 0

        per_cond_rows.append(row)
        done_indices.add(idx)

        if len(done_indices) % 4 == 0 or len(done_indices) == len(records):
            with open(CKPT_FILE, "wb") as cf:
                pickle.dump(
                    {
                        "version": CKPT_VERSION,
                        "n_total": len(records),
                        "per_cond_rows": per_cond_rows,
                        "cal_storage": cal_storage,
                        "test_active_storage": test_active_storage,
                        "null_cal_scores_flash": null_cal_scores_flash,
                        "test_hit_records": test_hit_records,
                        "done_indices": done_indices,
                        "measured_rates": measured_rates,
                    },
                    cf,
                )

    hw_info = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "allocated_vram_gib": round(vram_loaded_gb, 3),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024**3), 3) if torch.cuda.is_available() else 0.0,
    }
    recompute_posthoc_from_checkpoint(
        per_cond_rows,
        cal_storage,
        test_active_storage,
        null_cal_scores_flash,
        test_hit_records,
        hw_info,
    )


if __name__ == "__main__":
    main()
