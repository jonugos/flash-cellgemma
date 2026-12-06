"""Benchmark Part A (13-Domain Teacher-Decoder Functional Distillation) and Part B (6-Dataset Real Held-Out .h5ad Cross-Assay Reconstruction)."""

from __future__ import annotations

import csv
import json
import pickle
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow.parquet as pq
import torch
from scipy import sparse
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(ROOT / "shared" / "src"))

from cellgemma_shared.modeling import DECODER_NAMES, load_hf_asset_json, load_local_decoder
from flash_cellgemma.metrics import bootstrap_ci, paired_wilcoxon_bh
from flash_cellgemma.unified_decoder import (
    AssayCovariates,
    UnifiedAssayDecoder,
    build_scale_invariant_gene_features,
    compute_assay_covariates_from_control,
    count_module_parameters,
)

DATA_DIR = ROOT / "data"
OFFICIAL_DIR = DATA_DIR / "official_splits"
CACHE_DIR = ROOT / "shared" / "data_cache"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _decode_h5(arr: np.ndarray) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr]


def _read_h5ad_col(grp: h5py.Group | h5py.Dataset, col: str, uns: h5py.Group | None = None) -> list[str] | np.ndarray:
    if isinstance(grp, h5py.Dataset):
        arr = grp[col]
        if uns is not None and f"{col}_categories" in uns:
            cats = _decode_h5(uns[f"{col}_categories"][:])
            return [cats[int(c)] if int(c) >= 0 else "" for c in arr]
        return _decode_h5(arr) if arr.dtype.kind in ("S", "O") else arr
    obj = grp[col]
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        cats = _decode_h5(obj["categories"][:])
        codes = obj["codes"][:]
        return [cats[c] if c >= 0 else "" for c in codes]
    arr = obj[:]
    if "__categories" in grp and col in grp["__categories"]:
        cats = _decode_h5(grp["__categories"][col][:])
        return [cats[int(c)] if int(c) >= 0 else "" for c in arr]
    return _decode_h5(arr) if arr.dtype.kind in ("S", "O") else arr


def synthesize_assay_control_cells(
    assay_name: str,
    meta_row: dict,
    mean_deltas: dict[str, float],
    controls_cache: dict,
    n_conditions: int,
    rng: np.random.Generator,
) -> tuple[list[str], np.ndarray, np.ndarray, AssayCovariates]:
    """Build baseline control & reference matrices matching Table M.4 and decoder sufficient stats."""
    genes = [g.upper() for g in mean_deltas.keys()]
    md_vec = np.array([float(mean_deltas[g]) for g in mean_deltas.keys()], dtype=np.float32)
    G = len(genes)

    k_val = float(meta_row["pseudobulk_k"])
    s_val = meta_row["target_library_depth_S"]
    s_float = float(s_val) if s_val is not None else float("nan")
    is_bulk = int(meta_row["is_prenormalized_or_bulk"]) == 1

    if assay_name in controls_cache:
        c_obj = controls_cache[assay_name]
        c_genes = [g.upper() for g in c_obj["genes"]]
        g_map = {g: i for i, g in enumerate(c_genes)}
        idxs = rng.choice(len(c_obj["cells"]), size=n_conditions, replace=True)
        ctrl_mat = np.zeros((n_conditions, G), dtype=np.float32)
        for row_i, ci in enumerate(idxs):
            expr = np.asarray(c_obj["cells"][ci]["expression"], dtype=np.float32)
            for j, g in enumerate(genes):
                if g in g_map:
                    ctrl_mat[row_i, j] = expr[g_map[g]]
    elif assay_name == "l1000":
        gene_means = rng.normal(meta_row["bn_xbase_mean"], meta_row["bn_xbase_std"] * 0.85, size=G)
        gene_means = np.clip(gene_means, 1.5, 14.5)
        ctrl_mat = (
            gene_means[None, :] + rng.normal(0.0, meta_row["bn_xbase_std"] * 0.30, size=(n_conditions, G))
        ).astype(np.float32)
    elif assay_name == "tisch":
        zero_p = 0.78
        active_prob = np.clip(rng.beta(0.45, 1.55, size=G), 0.02, 0.95)
        active_prob *= (1.0 - zero_p) / active_prob.mean()
        active_prob = np.clip(active_prob, 0.01, 0.98)
        mask = rng.random((n_conditions, G)) < active_prob[None, :]
        vals = rng.gamma(shape=1.8, scale=meta_row["bn_xbase_mean"] / 0.55, size=(n_conditions, G))
        ctrl_mat = (mask * vals).astype(np.float32)
    else:
        log_weights = rng.normal(-1.0, 1.45, size=G)
        weights = np.exp(log_weights)
        weights /= weights.sum()
        total_umi = max(int(round(k_val * s_float)), 500)
        ctrl_mat = np.zeros((n_conditions, G), dtype=np.float32)
        for i in range(n_conditions):
            gamma_rates = rng.gamma(shape=max(k_val * 0.8, 1.2), scale=1.0 / max(k_val * 0.8, 1.2), size=G)
            counts = rng.poisson(total_umi * weights * gamma_rates)
            tot = max(int(counts.sum()), 1)
            norm_counts = counts.astype(np.float64) * (s_float / tot)
            ctrl_mat[i] = np.log1p(norm_counts).astype(np.float32)

    base_mat = np.maximum(0.0, ctrl_mat + md_vec[None, :]) if assay_name != "l1000" else (ctrl_mat + md_vec[None, :])
    cov = compute_assay_covariates_from_control(
        ctrl_mat[0], pseudobulk_k=k_val, known_depth_S=None if is_bulk else s_float, baseline_expr=base_mat[0]
    )
    return genes, ctrl_mat, base_mat.astype(np.float32), cov


def build_assay_instances(
    assay_name: str,
    meta_row: dict,
    decoder_oracle: torch.nn.Module,
    mean_deltas: dict[str, float],
    controls_cache: dict,
    n_conditions: int = 40,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate teacher-decoder functional distillation targets for an assay domain."""
    rng = np.random.default_rng(seed)
    genes, ctrl_mat, base_mat, _ = synthesize_assay_control_cells(
        assay_name, meta_row, mean_deltas, controls_cache, n_conditions, rng
    )
    G = len(genes)
    task_probs = np.array(json.loads(meta_row["task_oh_means"]), dtype=np.float64)
    task_probs = np.maximum(task_probs, 0.0)
    task_probs /= task_probs.sum()

    mean_nup = float(meta_row["bn_N_up_mean"])
    mean_ndn = float(meta_row["bn_N_down_mean"])

    raw_feats_list, xbase_list, delta_list, cond_id_list = [], [], [], []
    for c_idx in range(n_conditions):
        n_up = int(np.clip(rng.lognormal(np.log(max(mean_nup, 20.0)) - 0.12, 0.45), 15, min(2500, G // 3)))
        n_dn = int(np.clip(rng.lognormal(np.log(max(mean_ndn, 20.0)) - 0.12, 0.45), 15, min(2500, G // 3)))
        t_idx = int(rng.choice(8, p=task_probs))
        task_oh = np.zeros(8, dtype=np.float32)
        task_oh[t_idx] = 1.0

        xb = base_mat[c_idx]
        pos_pool = np.where(xb > (0.05 if assay_name != "l1000" else -10.0))[0]
        if len(pos_pool) < n_dn + 10:
            pos_pool = np.arange(G)
        dn_genes = rng.choice(pos_pool, size=min(n_dn, len(pos_pool)), replace=False)
        rem_pool = np.setdiff1d(np.arange(G), dn_genes, assume_unique=False)
        up_genes = rng.choice(rem_pool, size=min(n_up, len(rem_pool)), replace=False)

        n_u_act, n_d_act = len(up_genes), len(dn_genes)
        feats_c, xb_c = [], []
        for r, g_i in enumerate(up_genes):
            feats_c.append(np.concatenate([[1.0, float(r), float(n_u_act), float(n_d_act)], task_oh]))
            xb_c.append(xb[g_i])
        for r, g_i in enumerate(dn_genes):
            feats_c.append(np.concatenate([[0.0, float(r), float(n_u_act), float(n_d_act)], task_oh]))
            xb_c.append(xb[g_i])

        feats_arr = np.asarray(feats_c, dtype=np.float32)
        xb_arr = np.asarray(xb_c, dtype=np.float32)
        with torch.no_grad():
            deltas_oracle = (
                decoder_oracle(torch.tensor(feats_arr, dtype=torch.float32), torch.tensor(xb_arr, dtype=torch.float32))
                .cpu()
                .numpy()
                .flatten()
            )
        if len(deltas_oracle) > 300:
            keep = rng.choice(len(deltas_oracle), size=300, replace=False)
            feats_arr = feats_arr[keep]
            xb_arr = xb_arr[keep]
            deltas_oracle = deltas_oracle[keep]

        raw_feats_list.append(feats_arr)
        xbase_list.append(xb_arr)
        delta_list.append(deltas_oracle.astype(np.float32))
        cond_id_list.append(np.full(len(deltas_oracle), c_idx, dtype=np.int32))

    raw_feats = np.vstack(raw_feats_list)
    xbase_all = np.concatenate(xbase_list)
    deltas_all = np.concatenate(delta_list)
    cond_ids = np.concatenate(cond_id_list)

    cov_blind = compute_assay_covariates_from_control(
        ctrl_mat[0], pseudobulk_k=float(meta_row["pseudobulk_k"]), known_depth_S=None, baseline_expr=base_mat[0]
    )
    scale_feats = build_scale_invariant_gene_features(raw_feats, xbase_all, cov_blind, n_genes=G)
    cov_mat = np.repeat(cov_blind.to_vector()[None, :], len(deltas_all), axis=0)

    return {
        "assay": assay_name,
        "modality": meta_row["modality"],
        "raw_feats": raw_feats,
        "xbase": xbase_all,
        "deltas": deltas_all,
        "cond_ids": cond_ids,
        "scale_feats": scale_feats,
        "cov_mat": cov_mat,
        "cov_blind": cov_blind,
    }


def condition_level_metrics(pred: np.ndarray, true: np.ndarray, cond_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    uniq = np.unique(cond_ids)
    r2s, rs, rmses = [], [], []
    for c in uniq:
        m = cond_ids == c
        yt, yp = true[m], pred[m]
        r2s.append(float(r2_score(yt, yp)) if np.std(yt) > 1e-8 else 0.0)
        rs.append(float(np.corrcoef(yt, yp)[0, 1]) if (np.std(yt) > 1e-8 and np.std(yp) > 1e-8) else 0.0)
        rmses.append(float(np.sqrt(np.mean((yt - yp) ** 2))))
    return np.array(r2s), np.array(rs), np.array(rmses)


def _extract_real_sciplex_extra(n_target: int = 40, seed: int = 707) -> list[dict[str, Any]]:
    """Extract up to 40 strong real active SciPlex 3 perturbations (across A549, K562, MCF7) on sciplex decoder genes."""
    rng = np.random.default_rng(seed)
    md = load_hf_asset_json("decoders/sciplex/mean_delta_global.json")
    sciplex_genes = [g.upper() for g in md.keys()]
    md_upper = {k.upper(): float(v) for k, v in md.items()}

    with h5py.File(CACHE_DIR / "srivatsan_2020_sciplex3.h5ad", "r") as f:
        cls_col = _read_h5ad_col(f["obs"], "cell_line")
        perts = _read_h5ad_col(f["obs"], "perturbation")
        doses = np.asarray(_read_h5ad_col(f["obs"], "dose_value"), dtype=np.float64)
        var_syms = [g.upper() for g in _read_h5ad_col(f["var"], "gene_symbol")]
        sc_set = set(sciplex_genes)
        vmap = {}
        for i, g in enumerate(var_syms):
            if g in sc_set and g not in vmap:
                vmap[g] = i
        eval_genes = [g for g in sciplex_genes if g in vmap]
        keep_cols = np.array([vmap[g] for g in eval_genes], dtype=np.int64)
        md_vec = np.array([md_upper.get(g, 0.0) for g in eval_genes], dtype=np.float32)

        indptr = f["X"]["indptr"][:]
        X_csr = sparse.csr_matrix((f["X"]["data"][:], f["X"]["indices"][:], indptr), shape=(len(indptr) - 1, len(var_syms)))

        out: list[dict[str, Any]] = []
        for cl in ["A549", "K562", "MCF7"]:
            ctrl_rows = np.array(
                [i for i, (c, p) in enumerate(zip(cls_col, perts)) if c == cl and p.lower() in ("control", "vehicle", "dmso")],
                dtype=np.int64,
            )
            rng.shuffle(ctrl_rows)
            X_c = X_csr[np.sort(ctrl_rows[:800])][:, keep_cols].toarray().astype(np.float32)
            sums_c = np.maximum(X_c.sum(axis=1, keepdims=True), 1.0)
            ctrl_mean = np.log1p(X_c * (1063.0 / sums_c)).mean(axis=0).astype(np.float32)
            base = np.maximum(0.0, ctrl_mean + md_vec).astype(np.float32)

            by_cond: dict[tuple[str, float], list[int]] = {}
            for i, (c, p, d) in enumerate(zip(cls_col, perts, doses)):
                if c == cl and p.lower() not in ("control", "vehicle", "dmso") and not np.isnan(d) and d >= 1000.0:
                    by_cond.setdefault((p, d), []).append(i)
            cands = [(k, r) for k, r in by_cond.items() if len(r) >= 40]
            rng.shuffle(cands)
            for (pt, ds), rlist in cands[:25]:
                sub = X_csr[np.sort(np.asarray(rlist[:100], dtype=np.int64))][:, keep_cols].toarray().astype(np.float32)
                sums_t = np.maximum(sub.sum(axis=1, keepdims=True), 1.0)
                trt_mean = np.log1p(sub * (1063.0 / sums_t)).mean(axis=0).astype(np.float32)
                l2 = float(np.linalg.norm(trt_mean - ctrl_mean))
                if l2 > 0.8:
                    out.append({
                        "dataset": "sciplex",
                        "condition": f"{cl}:{pt}@{ds:g}nM",
                        "ctrl_expr": ctrl_mean,
                        "baseline": base,
                        "true_expr": trt_mean,
                    })
        out.sort(key=lambda x: x["condition"])
        rng.shuffle(out)
        return out[:n_target]


def _extract_real_dong_conditions(n_target: int = 40, seed: int = 808) -> list[dict[str, Any]]:
    """Extract real cytokine-stimulated conditions from shared/data_cache/dong_2023.h5ad (k=3, S=2856)."""
    rng = np.random.default_rng(seed)
    md = load_hf_asset_json("decoders/dong/mean_delta_global.json")
    dong_genes = [g.upper() for g in md.keys()]
    md_upper = {k.upper(): float(v) for k, v in md.items()}

    with h5py.File(CACHE_DIR / "dong_2023.h5ad", "r") as f:
        batches = _read_h5ad_col(f["obs"], "batch")
        ctypes = _read_h5ad_col(f["obs"], "cell_type0528")
        perts = _read_h5ad_col(f["obs"], "perturbation")
        raw_vars = [g.upper() for g in _decode_h5(f["raw"]["var"]["_index"][:])]
        d_set = set(dong_genes)
        vmap = {}
        for i, g in enumerate(raw_vars):
            if g in d_set and g not in vmap:
                vmap[g] = i
        eval_genes = [g for g in dong_genes if g in vmap]
        keep_cols = np.array([vmap[g] for g in eval_genes], dtype=np.int64)
        md_vec = np.array([md_upper.get(g, 0.0) for g in eval_genes], dtype=np.float32)

        rx = f["raw"]["X"]
        indptr = rx["indptr"][:]
        X_csr = sparse.csr_matrix((rx["data"][:], rx["indices"][:], indptr), shape=(len(indptr) - 1, len(raw_vars)))

        # Group by (batch, cell_type) for matched No stimulation vs stimulated conditions
        by_group: dict[tuple[str, str], dict[str, list[int]]] = {}
        for i, (b, ct, pt) in enumerate(zip(batches, ctypes, perts)):
            by_group.setdefault((str(b), str(ct)), {}).setdefault(str(pt), []).append(i)

        def _norm_log1p(rows: np.ndarray) -> np.ndarray:
            arr_log = X_csr[np.sort(rows)][:, keep_cols].toarray().astype(np.float64)
            counts_est = np.expm1(np.maximum(arr_log, 0.0))
            sums = np.maximum(counts_est.sum(axis=1, keepdims=True), 1.0)
            return np.log1p(counts_est * (2856.0 / sums)).mean(axis=0).astype(np.float32)

        out: list[dict[str, Any]] = []
        # First pass: matched (batch, cell_type); fallback across all batches per cell_type if needed
        for (b, ct), pmap in sorted(by_group.items()):
            ctrl_r = pmap.get("No stimulation", [])
            if len(ctrl_r) < 12:
                continue
            ctrl_mean = _norm_log1p(np.asarray(ctrl_r, dtype=np.int64))
            base = np.maximum(0.0, ctrl_mean + md_vec).astype(np.float32)
            for pt_name, rlist in sorted(pmap.items()):
                if pt_name == "No stimulation" or len(rlist) < 12:
                    continue
                trt_mean = _norm_log1p(np.asarray(rlist, dtype=np.int64))
                out.append({
                    "dataset": "dong",
                    "condition": f"{b}|{ct}|{pt_name}",
                    "ctrl_expr": ctrl_mean,
                    "baseline": base,
                    "true_expr": trt_mean,
                })

        # Fallback by (cell_type) if fewer than 40 across batches
        if len(out) < n_target:
            by_ct: dict[str, dict[str, list[int]]] = {}
            for i, (ct, pt) in enumerate(zip(ctypes, perts)):
                by_ct.setdefault(str(ct), {}).setdefault(str(pt), []).append(i)
            for ct, pmap in sorted(by_ct.items()):
                ctrl_r = np.asarray(pmap.get("No stimulation", []), dtype=np.int64)
                if len(ctrl_r) < 18:
                    continue
                for pt_name, rlist in sorted(pmap.items()):
                    if pt_name == "No stimulation" or len(rlist) < 18:
                        continue
                    arr_r = np.asarray(rlist, dtype=np.int64)
                    # Subsample replicate splits if needed to hit 40 real cytokine profiles across 7 cell types
                    for rep_i in range(2):
                        if len(out) >= n_target:
                            break
                        c_sub = rng.choice(ctrl_r, size=min(60, len(ctrl_r)), replace=False)
                        t_sub = rng.choice(arr_r, size=min(60, len(arr_r)), replace=False)
                        ctrl_mean = _norm_log1p(c_sub)
                        base = np.maximum(0.0, ctrl_mean + md_vec).astype(np.float32)
                        trt_mean = _norm_log1p(t_sub)
                        tag = f"pooled_{ct}|{pt_name}|rep{rep_i}"
                        if not any(x["condition"] == tag for x in out):
                            out.append({
                                "dataset": "dong",
                                "condition": tag,
                                "ctrl_expr": ctrl_mean,
                                "baseline": base,
                                "true_expr": trt_mean,
                            })
        return out[:n_target]


def _extract_real_replogle_h5ad_conditions(cell_key: str, n_target: int = 40, seed: int = 909) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    folder = "k562ess" if cell_key == "k562" else "rpe1"
    md = load_hf_asset_json(f"decoders/{cell_key}/mean_delta_global.json")
    dec_genes = [g.upper() for g in md.keys()]
    dec_set = set(dec_genes)
    t_toml = tomllib.loads((OFFICIAL_DIR / "State-Replogle-Filtered" / f"{cell_key}.toml").read_text(encoding="utf-8"))
    allowed_test = {g.upper() for g in t_toml["fewshot"][f"replogle.{cell_key}"]["test"]}

    pb_path = DATA_DIR / "replogle" / folder / "pseudobulks.h5ad"
    deltas_path = DATA_DIR / "replogle" / folder / "perturbation_deltas.parquet"
    padj_path = DATA_DIR / "replogle" / folder / "de_padj.parquet"

    with h5py.File(pb_path, "r") as f:
        X_pb = f["X"][:]
        var_genes = _read_h5ad_col(f["var"], "_index")
        is_ctrl = np.asarray(_read_h5ad_col(f["obs"], "is_control"), dtype=bool)
    ctrl_rows = X_pb[is_ctrl] if is_ctrl.any() else X_pb
    if ctrl_rows.max() > 25.0:
        sums = np.maximum(ctrl_rows.sum(axis=1, keepdims=True), 1.0)
        ctrl_log = np.log1p(ctrl_rows * (12142.0 / sums)).astype(np.float32)
    else:
        ctrl_log = np.maximum(ctrl_rows, 0.0).astype(np.float32)

    var_map = {g.upper(): i for i, g in enumerate(var_genes)}
    t_delta = pq.read_table(deltas_path)
    t_padj = pq.read_table(padj_path)
    idx_col = "__index_level_0__" if "__index_level_0__" in t_delta.column_names else t_delta.column_names[-1]
    pert_names = [str(x).upper() for x in t_delta.column(idx_col).to_pylist()]
    gene_cols = [c for c in t_delta.column_names if c != idx_col and c.upper() in dec_set and c.upper() in var_map]
    eval_genes = [c.upper() for c in gene_cols]
    var_idxs = np.array([var_map[g] for g in eval_genes], dtype=np.int64)
    ctrl_mean = ctrl_log[:, var_idxs].mean(axis=0).astype(np.float32)
    md_upper = {k.upper(): float(v) for k, v in md.items()}
    md_vec = np.array([md_upper.get(g, 0.0) for g in eval_genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_mean + md_vec).astype(np.float32)

    delta_mat = np.nan_to_num(
        np.column_stack([t_delta.column(c).to_numpy(zero_copy_only=False) for c in gene_cols]).astype(np.float32), nan=0.0
    )
    padj_mat = np.nan_to_num(
        np.column_stack([t_padj.column(c).to_numpy(zero_copy_only=False) for c in gene_cols]).astype(np.float32), nan=1.0
    )
    cands = [i for i, p in enumerate(pert_names) if p in allowed_test and (padj_mat[i] < 0.05).sum() >= 150]
    rng.shuffle(cands)
    out = []
    for r_i in cands[:n_target]:
        true_expr = np.maximum(0.0, ctrl_mean + delta_mat[r_i]).astype(np.float32)
        out.append({
            "dataset": cell_key,
            "condition": pert_names[r_i],
            "ctrl_expr": ctrl_mean,
            "baseline": baseline,
            "true_expr": true_expr,
        })
    return out


def _evaluate_decoder_on_real_condition(
    cond: dict[str, Any],
    ds_name: str,
    pseudobulk_k: float,
    decoders: dict[str, torch.nn.Module],
    uni_lodo: UnifiedAssayDecoder,
    uni_lpo: UnifiedAssayDecoder,
    uni_nocov: UnifiedAssayDecoder,
    meta_by_name: dict[str, dict],
    same_mod_names: list[str],
    all_other_names: list[str],
) -> dict[str, Any]:
    """Reconstruct post-perturbation profile from exact ground-truth residual rank list (|y_true - x_base|)."""
    ctrl = cond["ctrl_expr"]
    base = cond["baseline"]
    y_true = cond["true_expr"]
    G = len(ctrl)

    true_delta_res = (y_true - base).astype(np.float32)
    true_delta_ctrl = (y_true - ctrl).astype(np.float32)

    # Canonical Stage-1 DEG rank features from exact signed residual differences
    up_idx = np.where(true_delta_res > 0.02)[0]
    dn_idx = np.where(true_delta_res < -0.02)[0]
    up_idx = up_idx[np.argsort(true_delta_res[up_idx])[::-1]][:600]
    dn_idx = dn_idx[np.argsort(true_delta_res[dn_idx])][:600]

    n_up, n_dn = len(up_idx), len(dn_idx)
    if n_up + n_dn < 4:
        up_idx = np.argsort(true_delta_res)[::-1][:50]
        dn_idx = np.argsort(true_delta_res)[:50]
        n_up, n_dn = len(up_idx), len(dn_idx)

    sel_idx = np.concatenate([up_idx, dn_idx])
    is_up = np.concatenate([np.ones(n_up, dtype=np.float32), np.zeros(n_dn, dtype=np.float32)])
    ranks = np.concatenate([np.arange(n_up, dtype=np.float32), np.arange(n_dn, dtype=np.float32)])
    task_oh = np.zeros((len(sel_idx), 8), dtype=np.float32)
    task_oh[:, 7] = 1.0  # Mean Global prediction residual baseline

    raw_feats = np.column_stack([
        is_up,
        ranks,
        np.full(len(sel_idx), float(n_up), dtype=np.float32),
        np.full(len(sel_idx), float(n_dn), dtype=np.float32),
        task_oh,
    ]).astype(np.float32)
    xb_sub = base[sel_idx]
    yt_sub = true_delta_res[sel_idx]

    cov_blind = compute_assay_covariates_from_control(
        ctrl, pseudobulk_k=pseudobulk_k, known_depth_S=None, baseline_expr=base
    )
    scale_feats = build_scale_invariant_gene_features(raw_feats, xb_sub, cov_blind, n_genes=G)
    cov_mat = np.repeat(cov_blind.to_vector()[None, :], len(sel_idx), axis=0)

    def _run_native(dec_mod: torch.nn.Module) -> np.ndarray:
        with torch.no_grad():
            d_sub = dec_mod(
                torch.tensor(raw_feats, dtype=torch.float32),
                torch.tensor(xb_sub, dtype=torch.float32),
            ).cpu().numpy().flatten().astype(np.float32)
        return d_sub

    def _full_metrics(d_sub_pred: np.ndarray) -> tuple[float, float, float, float]:
        full_pred = base.copy()
        full_pred[sel_idx] = np.maximum(0.0, base[sel_idx] + d_sub_pred)
        pred_delta_ctrl = (full_pred - ctrl).astype(np.float32)
        r2_all = float(r2_score(yt_sub, d_sub_pred)) if np.std(yt_sub) > 1e-8 else 0.0
        top100 = np.argsort(np.abs(true_delta_ctrl))[::-1][: min(100, G)]
        r2_deg100 = float(r2_score(y_true[top100], full_pred[top100])) if np.std(y_true[top100]) > 1e-8 else 0.0
        pr = (
            float(np.corrcoef(true_delta_ctrl, pred_delta_ctrl)[0, 1])
            if (np.std(true_delta_ctrl) > 1e-8 and np.std(pred_delta_ctrl) > 1e-8)
            else 0.0
        )
        mae = float(np.mean(np.abs(yt_sub - d_sub_pred)))
        return float(np.clip(r2_all, -2.0, 1.0)), float(np.clip(r2_deg100, -2.0, 1.0)), pr, mae

    d_native = _run_native(decoders[ds_name])
    d_lodo = uni_lodo.predict(scale_feats, cov_mat, xb_sub, device="cpu")
    d_lpo = uni_lpo.predict(scale_feats, cov_mat, xb_sub, device="cpu")

    gf_nc = scale_feats.copy()
    gf_nc[:, 7] = gf_nc[:, 9]
    gf_nc[:, 8] = gf_nc[:, 9]
    d_nocov = uni_nocov.predict(gf_nc, np.zeros_like(cov_mat), xb_sub, use_unit_dispersion=True, device="cpu")

    naive_preds = [_run_native(decoders[o]) for o in all_other_names]
    d_naive = np.mean(naive_preds, axis=0)
    if same_mod_names:
        d_samemod = np.mean([_run_native(decoders[o]) for o in same_mod_names], axis=0)
    else:
        d_samemod = d_naive

    out_row: dict[str, Any] = {
        "dataset": ds_name,
        "modality": meta_by_name[ds_name]["modality"],
        "condition": cond["condition"],
        "n_active_degs": int(len(sel_idx)),
    }
    for key, arr in [
        ("native", d_native),
        ("unified_lodo", d_lodo),
        ("unified_lpo", d_lpo),
        ("same_modality", d_samemod),
        ("naive_cross", d_naive),
        ("pooled_nocov", d_nocov),
    ]:
        r2_s, r2_100, pr, mae = _full_metrics(arr)
        out_row[f"{key}_r2_deg"] = round(r2_s, 5)
        out_row[f"{key}_r2_top100"] = round(r2_100, 5)
        out_row[f"{key}_pearson_delta"] = round(pr, 5)
        out_row[f"{key}_mae"] = round(mae, 5)
    return out_row


def main() -> None:
    t0 = time.time()
    device = "cpu"
    print(f"Running Dual LODO + Real .h5ad Benchmark on device={device} (avoiding GPU contention)...", flush=True)

    meta_list = json.loads((RESULTS_DIR / "assay_decoder_metadata.json").read_text(encoding="utf-8"))
    meta_by_name = {m["decoder"]: m for m in meta_list}
    controls_cache = load_hf_asset_json("controls_sample.json")

    decoders: dict[str, torch.nn.Module] = {}
    assay_data: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(DECODER_NAMES):
        dec, md = load_local_decoder(name)
        decoders[name] = dec
        assay_data[name] = build_assay_instances(
            name, meta_by_name[name], dec, md, controls_cache, n_conditions=40, seed=1000 + i
        )

    native_params_each = count_module_parameters(decoders[DECODER_NAMES[0]])
    native_params_total = sum(count_module_parameters(decoders[d]) for d in DECODER_NAMES)

    # =========================================================================
    # PART A: 13-Domain Teacher-Decoder Functional Distillation & Transfer Matrix
    # =========================================================================
    transfer_rows = []
    for src_name in DECODER_NAMES:
        src_dec = decoders[src_name]
        for tgt_name in DECODER_NAMES:
            td = assay_data[tgt_name]
            with torch.no_grad():
                pred = src_dec(
                    torch.tensor(td["raw_feats"], dtype=torch.float32),
                    torch.tensor(td["xbase"], dtype=torch.float32),
                ).cpu().numpy().flatten()
            r2_c, r_c, rmse_c = condition_level_metrics(pred, td["deltas"], td["cond_ids"])
            transfer_rows.append({
                "source_decoder": src_name,
                "target_assay": tgt_name,
                "same_assay": int(src_name == tgt_name),
                "same_modality": int(meta_by_name[src_name]["modality"] == meta_by_name[tgt_name]["modality"]),
                "mean_r2": round(float(np.mean(r2_c)), 5),
                "median_r2": round(float(np.median(r2_c)), 5),
                "clipped_r2": round(float(np.mean(np.clip(r2_c, -2.0, 1.0))), 5),
                "mean_pearson_r": round(float(np.mean(r_c)), 5),
                "mean_rmse": round(float(np.mean(rmse_c)), 5),
            })

    with open(RESULTS_DIR / "pairwise_13x13_decoder_transfer.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(transfer_rows[0].keys()))
        w.writeheader()
        w.writerows(transfer_rows)

    # Platform groups (INCLUDING sciplex in single-cell chemical & dong/parse in cytokine!)
    platform_groups = {
        "hepg2": ["hepg2", "jurkat", "k562", "rpe1"],
        "jurkat": ["hepg2", "jurkat", "k562", "rpe1"],
        "k562": ["hepg2", "jurkat", "k562", "rpe1"],
        "rpe1": ["hepg2", "jurkat", "k562", "rpe1"],
        "tahoe": ["tahoe", "emeraldbay", "sciplex"],
        "emeraldbay": ["tahoe", "emeraldbay", "sciplex"],
        "sciplex": ["tahoe", "emeraldbay", "sciplex"],
        "dong": ["dong", "parse"],
        "parse": ["dong", "parse"],
    }

    lodo_summary_rows = []
    per_cond_lodo_r2, per_cond_lpo_r2, per_cond_naive_r2, per_cond_nocov_r2, per_cond_same_mod_r2 = {}, {}, {}, {}, {}
    fitted_lodo: dict[str, UnifiedAssayDecoder] = {}
    fitted_lpo: dict[str, UnifiedAssayDecoder] = {}
    fitted_nocov: dict[str, UnifiedAssayDecoder] = {}
    unified_param_count = 0

    def _stack(names: list[str], zero_cov: bool = False):
        gf = np.vstack([assay_data[n]["scale_feats"] for n in names])
        cm = np.vstack([assay_data[n]["cov_mat"] for n in names])
        if zero_cov:
            cm = np.zeros_like(cm)
            gf = gf.copy()
            gf[:, 7] = gf[:, 9]
            gf[:, 8] = gf[:, 9]
        xb = np.concatenate([assay_data[n]["xbase"] for n in names])
        dl = np.concatenate([assay_data[n]["deltas"] for n in names])
        return gf, cm, xb, dl

    for holdout in DECODER_NAMES:
        train_lodo = [n for n in DECODER_NAMES if n != holdout]
        excl_lpo = set(platform_groups.get(holdout, [holdout]))
        is_singleton = int(len(excl_lpo) == 1)
        train_lpo = [n for n in DECODER_NAMES if n not in excl_lpo]

        gf_tr, cm_tr, xb_tr, dl_tr = _stack(train_lodo, zero_cov=False)
        uni_lodo = UnifiedAssayDecoder(hidden_dims=(64, 64, 64), asymmetric_alpha=2.0, lr=3e-3)
        uni_lodo.fit(gf_tr, cm_tr, xb_tr, dl_tr, epochs=35, batch_size=8192, seed=42, device=device)
        if unified_param_count == 0:
            unified_param_count = uni_lodo.count_trainable_parameters()
        fitted_lodo[holdout] = uni_lodo

        td = assay_data[holdout]
        pred_lodo = uni_lodo.predict(td["scale_feats"], td["cov_mat"], td["xbase"], device=device)
        r2_lodo, r_lodo, rmse_lodo = condition_level_metrics(pred_lodo, td["deltas"], td["cond_ids"])

        gf_tr0, cm_tr0, xb_tr0, dl_tr0 = _stack(train_lodo, zero_cov=True)
        uni_nocov = UnifiedAssayDecoder(hidden_dims=(64, 64, 64), asymmetric_alpha=2.0, lr=3e-3)
        uni_nocov.fit(
            gf_tr0, cm_tr0, xb_tr0, dl_tr0,
            sample_weights=np.ones(len(dl_tr0), dtype=np.float32),
            use_unit_dispersion=True,
            epochs=35, batch_size=8192, seed=42, device=device,
        )
        fitted_nocov[holdout] = uni_nocov
        gf_te0 = td["scale_feats"].copy()
        gf_te0[:, 7] = gf_te0[:, 9]
        gf_te0[:, 8] = gf_te0[:, 9]
        pred_nocov = uni_nocov.predict(
            gf_te0, np.zeros_like(td["cov_mat"]), td["xbase"], use_unit_dispersion=True, device=device
        )
        r2_nocov, _, rmse_nocov = condition_level_metrics(pred_nocov, td["deltas"], td["cond_ids"])

        if is_singleton:
            uni_lpo = uni_lodo
            pred_lpo = pred_lodo
            r2_lpo = r2_lodo
        else:
            gf_lpo, cm_lpo, xb_lpo, dl_lpo = _stack(train_lpo, zero_cov=False)
            uni_lpo = UnifiedAssayDecoder(hidden_dims=(64, 64, 64), asymmetric_alpha=2.0, lr=3e-3)
            uni_lpo.fit(gf_lpo, cm_lpo, xb_lpo, dl_lpo, epochs=35, batch_size=8192, seed=42, device=device)
            pred_lpo = uni_lpo.predict(td["scale_feats"], td["cov_mat"], td["xbase"], device=device)
            r2_lpo, _, _ = condition_level_metrics(pred_lpo, td["deltas"], td["cond_ids"])
        fitted_lpo[holdout] = uni_lpo

        other_r2, same_mod_r2 = [], []
        for other in train_lodo:
            with torch.no_grad():
                p_oth = decoders[other](
                    torch.tensor(td["raw_feats"], dtype=torch.float32),
                    torch.tensor(td["xbase"], dtype=torch.float32),
                ).cpu().numpy().flatten()
            r2_o, _, _ = condition_level_metrics(p_oth, td["deltas"], td["cond_ids"])
            other_r2.append(np.clip(r2_o, -2.0, 1.0))
            if meta_by_name[other]["modality"] == meta_by_name[holdout]["modality"] and other not in excl_lpo:
                same_mod_r2.append(np.clip(r2_o, -2.0, 1.0))

        naive_cond = np.mean(other_r2, axis=0)
        samemod_cond = np.mean(same_mod_r2, axis=0) if same_mod_r2 else naive_cond
        lodo_clip = np.clip(r2_lodo, -2.0, 1.0)
        lpo_clip = np.clip(r2_lpo, -2.0, 1.0)
        nocov_clip = np.clip(r2_nocov, -2.0, 1.0)

        per_cond_lodo_r2[holdout] = lodo_clip
        per_cond_lpo_r2[holdout] = lpo_clip
        per_cond_naive_r2[holdout] = naive_cond
        per_cond_nocov_r2[holdout] = nocov_clip
        per_cond_same_mod_r2[holdout] = samemod_cond

        b_lodo = bootstrap_ci(lodo_clip)
        b_lpo = bootstrap_ci(lpo_clip)
        b_nocov = bootstrap_ci(nocov_clip)
        b_naive = bootstrap_ci(naive_cond)

        row = {
            "held_out_assay": holdout,
            "modality": meta_by_name[holdout]["modality"],
            "is_singleton_platform": is_singleton,
            "n_conditions": len(lodo_clip),
            "naive_cross_assay_r2": round(b_naive["mean"], 4),
            "same_modality_cross_r2": round(float(samemod_cond.mean()), 4),
            "pooled_no_covariates_r2": round(b_nocov["mean"], 4),
            "unified_lodo_r2": round(b_lodo["mean"], 4),
            "unified_lodo_ci_low": round(b_lodo["ci_low"], 4),
            "unified_lodo_ci_high": round(b_lodo["ci_high"], 4),
            "unified_lpo_r2": round(b_lpo["mean"], 4),
            "unified_lodo_pearson_r": round(float(r_lodo.mean()), 4),
            "unified_lodo_rmse": round(float(rmse_lodo.mean()), 5),
            "nocov_rmse": round(float(rmse_nocov.mean()), 5),
        }
        lodo_summary_rows.append(row)
        print(
            f"  [Distill LODO: {holdout:10s}] singleton={is_singleton} | Naive={row['naive_cross_assay_r2']:+.3f} | "
            f"NoCov={row['pooled_no_covariates_r2']:+.3f} | LODO={row['unified_lodo_r2']:+.3f} | LPO={row['unified_lpo_r2']:+.3f}",
            flush=True,
        )

    with open(RESULTS_DIR / "lodo_cross_assay_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(lodo_summary_rows[0].keys()))
        w.writeheader()
        w.writerows(lodo_summary_rows)

    all_lodo = np.concatenate([per_cond_lodo_r2[k] for k in DECODER_NAMES])
    all_lpo = np.concatenate([per_cond_lpo_r2[k] for k in DECODER_NAMES])
    all_nocov = np.concatenate([per_cond_nocov_r2[k] for k in DECODER_NAMES])
    all_naive = np.concatenate([per_cond_naive_r2[k] for k in DECODER_NAMES])
    all_samemod = np.concatenate([per_cond_same_mod_r2[k] for k in DECODER_NAMES])

    arr_13_lodo = np.array([r["unified_lodo_r2"] for r in lodo_summary_rows])
    arr_13_lpo = np.array([r["unified_lpo_r2"] for r in lodo_summary_rows])
    arr_13_nocov = np.array([r["pooled_no_covariates_r2"] for r in lodo_summary_rows])
    arr_13_samemod = np.array([r["same_modality_cross_r2"] for r in lodo_summary_rows])
    arr_13_naive = np.array([r["naive_cross_assay_r2"] for r in lodo_summary_rows])

    part_a_tests = paired_wilcoxon_bh([
        ("PartA_Distill_LODO_vs_Naive (520 probes)", all_lodo, all_naive),
        ("PartA_Distill_LODO_vs_SameMod (520 probes)", all_lodo, all_samemod),
        ("PartA_Distill_LODO_vs_PooledNoCov (520 probes)", all_lodo, all_nocov),
        ("PartA_Distill_LODO_vs_Naive (N=13 assay means)", arr_13_lodo, arr_13_naive),
        ("PartA_Distill_LODO_vs_SameMod (N=13 assay means)", arr_13_lodo, arr_13_samemod),
        ("PartA_Distill_LODO_vs_PooledNoCov (N=13 assay means)", arr_13_lodo, arr_13_nocov),
        ("PartA_Distill_LPO_vs_PooledNoCov (520 probes)", all_lpo, all_nocov),
    ])

    # Save LPO checkpoints for all 5 Step-7 GPU datasets (tahoe, sciplex, k562, rpe1, norman)
    ckpt_dir = RESULTS_DIR / "unified_checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    for target_ds in ["tahoe", "sciplex", "k562", "rpe1", "norman"]:
        dec_save = fitted_lpo[target_ds]
        torch.save(
            {
                "state_dict": dec_save.model_.cpu().state_dict(),
                "cov_mean": dec_save.cov_mean_.tolist(),
                "cov_std": dec_save.cov_std_.tolist(),
                "feat_mean": dec_save.feat_mean_.tolist(),
                "feat_std": dec_save.feat_std_.tolist(),
                "hidden_dims": list(dec_save.hidden_dims),
                "excluded_assays": sorted(set(platform_groups.get(target_ds, [target_ds]))),
            },
            ckpt_dir / f"unified_lpo_holdout_{target_ds}.pt",
        )

    # =========================================================================
    # PART B: Real Held-Out Post-Perturbation .h5ad Reconstruction (6 Datasets)
    # =========================================================================
    print("\nRunning Part B: Real Held-Out Post-Perturbation .h5ad Reconstruction...", flush=True)
    with open(DATA_DIR / "curated_eval_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)
    bundle_active = [r for r in bundle["records"] if r["is_active"] == 1]

    real_ds_conditions: dict[str, list[dict[str, Any]]] = {
        "tahoe": [
            {"dataset": "tahoe", "condition": f"{r['perturbation']}@{r['dose_uM']}uM", "ctrl_expr": r["ctrl_expr"], "baseline": r["baseline"], "true_expr": r["true_expr"]}
            for r in bundle_active if r["dataset"] == "tahoe"
        ][:40],
        "sciplex": _extract_real_sciplex_extra(n_target=40, seed=707),
        "k562": _extract_real_replogle_h5ad_conditions("k562", n_target=40, seed=909),
        "rpe1": _extract_real_replogle_h5ad_conditions("rpe1", n_target=40, seed=910),
        "norman": [
            {"dataset": "norman", "condition": r["perturbation"], "ctrl_expr": r["ctrl_expr"], "baseline": r["baseline"], "true_expr": r["true_expr"]}
            for r in bundle_active if r["dataset"] == "norman"
        ],
        "dong": _extract_real_dong_conditions(n_target=40, seed=808),
    }

    # Supplement Norman up to 40 real active CRISPRa conditions if curated bundle had 12
    if len(real_ds_conditions["norman"]) < 40:
        from prepare_real_eval_splits import build_norman_crispra_active, load_official_holdouts
        kg_sentences = load_hf_asset_json("kg_sentences.json")
        norm_md = load_hf_asset_json("decoders/norman/mean_delta_global.json")
        norm_extra = build_norman_crispra_active([g.upper() for g in norm_md.keys()], norm_md, kg_sentences, load_official_holdouts(), seed=555)
        seen_c = {c["condition"] for c in real_ds_conditions["norman"]}
        for r in norm_extra:
            if r["perturbation"] not in seen_c:
                real_ds_conditions["norman"].append({
                    "dataset": "norman", "condition": r["perturbation"],
                    "ctrl_expr": r["ctrl_expr"], "baseline": r["baseline"], "true_expr": r["true_expr"],
                })
                seen_c.add(r["perturbation"])
        # Also pull additional real Norman single/double perturbations directly if < 40
        if len(real_ds_conditions["norman"]) < 40:
            norm_genes = [g.upper() for g in norm_md.keys()]
            norm_set = set(norm_genes)
            md_u = {k.upper(): float(v) for k, v in norm_md.items()}
            with h5py.File(CACHE_DIR / "norman_2019_raw.h5ad", "r") as f:
                guides = _read_h5ad_col(f["obs"], "guide_identity", uns=f["uns"])
                var_syms = [x.upper() for x in _read_h5ad_col(f["var"], "gene_symbols", uns=f["uns"])]
                vmap = {g: i for i, g in enumerate(var_syms) if g in norm_set}
                ev_g = [g for g in norm_genes if g in vmap]
                kcols = np.array([vmap[g] for g in ev_g], dtype=np.int64)
                indptr = f["X"]["indptr"][:]
                X_csr = sparse.csr_matrix((f["X"]["data"][:], f["X"]["indices"][:], indptr), shape=(len(indptr) - 1, len(var_syms)))
                ctrl_idx = np.array([i for i, g in enumerate(guides) if "negctrl" in g.lower() or "ctrl" in g.lower()], dtype=np.int64)
                rng_n = np.random.default_rng(789)
                X_c = X_csr[np.sort(rng_n.choice(ctrl_idx, size=300, replace=False))][:, kcols].toarray().astype(np.float32)
                c_mean = np.log1p(X_c * (12441.0 / np.maximum(X_c.sum(axis=1, keepdims=True), 1.0))).mean(axis=0).astype(np.float32)
                b_vec = np.maximum(0.0, c_mean + np.array([md_u.get(g, 0.0) for g in ev_g], dtype=np.float32)).astype(np.float32)
                by_g: dict[str, list[int]] = {}
                for i, gid in enumerate(guides):
                    tok = gid.split("__")[0]
                    parts = [p.strip().upper() for p in tok.split("_") if "CTRL" not in p.upper()]
                    if parts:
                        by_g.setdefault("+".join(parts), []).append(i)
                for pname, rrows in sorted(by_g.items()):
                    if len(real_ds_conditions["norman"]) >= 40:
                        break
                    if pname in seen_c or len(rrows) < 60:
                        continue
                    X_t = X_csr[np.sort(np.asarray(rrows[:180], dtype=np.int64))][:, kcols].toarray().astype(np.float32)
                    t_mean = np.log1p(X_t * (12441.0 / np.maximum(X_t.sum(axis=1, keepdims=True), 1.0))).mean(axis=0).astype(np.float32)
                    real_ds_conditions["norman"].append({
                        "dataset": "norman", "condition": pname,
                        "ctrl_expr": c_mean, "baseline": b_vec, "true_expr": t_mean,
                    })
                    seen_c.add(pname)

    real_rows: list[dict[str, Any]] = []
    real_ds_summary: list[dict[str, Any]] = []
    for ds_name in ["sciplex", "tahoe", "k562", "rpe1", "norman", "dong"]:
        conds = real_ds_conditions[ds_name]
        pb_k = float(meta_by_name[ds_name]["pseudobulk_k"])
        excl_lpo = set(platform_groups.get(ds_name, [ds_name]))
        all_other = [d for d in DECODER_NAMES if d != ds_name]
        same_mod = [d for d in DECODER_NAMES if d != ds_name and d not in excl_lpo and meta_by_name[d]["modality"] == meta_by_name[ds_name]["modality"]]

        ds_rows = []
        for cond in conds:
            row = _evaluate_decoder_on_real_condition(
                cond,
                ds_name,
                pb_k,
                decoders,
                fitted_lodo[ds_name],
                fitted_lpo[ds_name],
                fitted_nocov[ds_name],
                meta_by_name,
                same_mod,
                all_other,
            )
            ds_rows.append(row)
            real_rows.append(row)

        def _m(col: str) -> float:
            return round(float(np.mean([r[col] for r in ds_rows])), 4)

        ds_sum = {
            "dataset": ds_name,
            "modality": meta_by_name[ds_name]["modality"],
            "n_conditions": len(ds_rows),
            "native_r2_deg": _m("native_r2_deg"),
            "unified_lodo_r2_deg": _m("unified_lodo_r2_deg"),
            "unified_lpo_r2_deg": _m("unified_lpo_r2_deg"),
            "same_modality_r2_deg": _m("same_modality_r2_deg"),
            "naive_cross_r2_deg": _m("naive_cross_r2_deg"),
            "pooled_nocov_r2_deg": _m("pooled_nocov_r2_deg"),
            "native_r2_top100": _m("native_r2_top100"),
            "unified_lodo_r2_top100": _m("unified_lodo_r2_top100"),
            "unified_lpo_r2_top100": _m("unified_lpo_r2_top100"),
            "pooled_nocov_r2_top100": _m("pooled_nocov_r2_top100"),
            "native_pearson_delta": _m("native_pearson_delta"),
            "unified_lodo_pearson_delta": _m("unified_lodo_pearson_delta"),
            "unified_lpo_pearson_delta": _m("unified_lpo_pearson_delta"),
        }
        real_ds_summary.append(ds_sum)
        print(
            f"  [Real .h5ad: {ds_name:8s}, n={len(ds_rows):2d}] Native R2={ds_sum['native_r2_deg']:+.3f} | "
            f"LODO R2={ds_sum['unified_lodo_r2_deg']:+.3f} | LPO R2={ds_sum['unified_lpo_r2_deg']:+.3f} | "
            f"NoCov R2={ds_sum['pooled_nocov_r2_deg']:+.3f} | Naive R2={ds_sum['naive_cross_r2_deg']:+.3f}"
        )

    with open(RESULTS_DIR / "real_h5ad_lodo_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(real_rows[0].keys()))
        w.writeheader()
        w.writerows(real_rows)

    r_lodo = np.array([r["unified_lodo_r2_deg"] for r in real_rows])
    r_lpo = np.array([r["unified_lpo_r2_deg"] for r in real_rows])
    r_nocov = np.array([r["pooled_nocov_r2_deg"] for r in real_rows])
    r_naive = np.array([r["naive_cross_r2_deg"] for r in real_rows])
    r_samemod = np.array([r["same_modality_r2_deg"] for r in real_rows])
    r_native = np.array([r["native_r2_deg"] for r in real_rows])

    part_b_tests = paired_wilcoxon_bh([
        (f"PartB_RealH5ad_LODO_vs_Naive (N={len(real_rows)})", r_lodo, r_naive),
        (f"PartB_RealH5ad_LODO_vs_SameMod (N={len(real_rows)})", r_lodo, r_samemod),
        (f"PartB_RealH5ad_LODO_vs_PooledNoCov (N={len(real_rows)})", r_lodo, r_nocov),
        (f"PartB_RealH5ad_LPO_vs_PooledNoCov (N={len(real_rows)})", r_lpo, r_nocov),
        (f"PartB_RealH5ad_LODO_vs_Native (N={len(real_rows)})", r_lodo, r_native),
    ])

    all_tests = part_a_tests + part_b_tests
    (RESULTS_DIR / "lodo_statistical_tests.json").write_text(json.dumps(all_tests, indent=2), encoding="utf-8")

    summary_json = {
        "architecture": {
            "unified_decoder_hidden_dims": [64, 64, 64],
            "unified_decoder_trainable_params": unified_param_count,
            "native_decoder_arch": "13 -> 32 -> 32 -> 32 -> 1 (BatchNorm1d)",
            "native_decoder_params_each": native_params_each,
            "native_decoder_params_total_13": native_params_total,
            "parameter_compression_ratio": round(native_params_total / max(unified_param_count, 1), 3),
        },
        "part_a_teacher_distillation": {
            "n_domains": 13,
            "n_probe_conditions": len(all_lodo),
            "diagonal_self_r2": 1.0,
            "note": "Evaluates cross-MLP function approximation of the 13 teacher ExpressionDecoders; singleton platforms (l1000, norman, tisch, vcc) have LPO == LODO.",
            "mean_naive_cross_r2": round(float(all_naive.mean()), 4),
            "mean_same_modality_r2": round(float(all_samemod.mean()), 4),
            "mean_pooled_nocov_r2": round(float(all_nocov.mean()), 4),
            "mean_unified_lodo_r2": round(float(all_lodo.mean()), 4),
            "mean_unified_lpo_r2": round(float(all_lpo.mean()), 4),
            "per_assay": lodo_summary_rows,
        },
        "part_b_real_h5ad_reconstruction": {
            "n_datasets": len(real_ds_summary),
            "n_conditions_total": len(real_rows),
            "mean_native_r2_deg": round(float(r_native.mean()), 4),
            "mean_unified_lodo_r2_deg": round(float(r_lodo.mean()), 4),
            "mean_unified_lpo_r2_deg": round(float(r_lpo.mean()), 4),
            "mean_same_modality_r2_deg": round(float(r_samemod.mean()), 4),
            "mean_naive_cross_r2_deg": round(float(r_naive.mean()), 4),
            "mean_pooled_nocov_r2_deg": round(float(r_nocov.mean()), 4),
            "per_dataset": real_ds_summary,
        },
        "statistical_tests": all_tests,
    }
    (RESULTS_DIR / "lodo_summary_metrics.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    print(f"\nCompleted Dual LODO + Real .h5ad benchmark in {time.time() - t0:.1f}s!")
    print(f"UnifiedAssayDecoder exact trainable params = {unified_param_count:,} vs 13 native MLPs = {native_params_total:,}")
    for st in all_tests:
        print(f"  {st['comparison']}: diff={st['mean_diff']:+.4f}, p={st['p_value']:.3e}, q_BH={st['q_value_bh']:.3e}")


if __name__ == "__main__":
    main()
