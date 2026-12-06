"""Curate 200 SFT-clean, cell-line/dose-matched real perturbation conditions across 5 datasets:
Tahoe-100M (A549), SciPlex 3 (A549), Replogle (K562, RPE1), and Norman CRISPRa (K562).
"""

from __future__ import annotations

import json
import pickle
import re
import sys
import tomllib
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import pyarrow.parquet as pq
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(ROOT / "shared" / "src"))

from cellgemma_shared.modeling import build_prompt, load_hf_asset_json

DATA_DIR = ROOT / "data"
OFFICIAL_DIR = DATA_DIR / "official_splits"
CACHE_DIR = ROOT / "shared" / "data_cache"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_GENE_RE = re.compile(r"^(OR[0-9]+[A-Z].*|KRTAP[0-9]+.*)$")


def _select_expressed_clean_genes(
    genes: Sequence[str],
    ctrl_matrix: np.ndarray,
    extra_keep_mask: np.ndarray | None = None,
) -> tuple[list[str], np.ndarray]:
    """Filter out olfactory receptor (OR*), keratin-associated (KRTAP*), and 0-expressed genes."""
    max_expr = ctrl_matrix.max(axis=0)
    keep = np.array(
        [
            (not ARTIFACT_GENE_RE.match(g.upper()))
            and (float(max_expr[i]) > 1e-8)
            and (True if extra_keep_mask is None else bool(extra_keep_mask[i]))
            for i, g in enumerate(genes)
        ],
        dtype=bool,
    )
    clean_genes = [str(g).upper() for g, k in zip(genes, keep) if k]
    return clean_genes, keep


def _decode_h5_strings(arr: np.ndarray) -> list[str]:
    return [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr]


def _read_h5ad_col(grp: h5py.Group | h5py.Dataset, col: str, uns: h5py.Group | None = None) -> list[str] | np.ndarray:
    if isinstance(grp, h5py.Dataset):
        arr = grp[col]
        if uns is not None and f"{col}_categories" in uns:
            cats = _decode_h5_strings(uns[f"{col}_categories"][:])
            return [cats[int(c)] if int(c) >= 0 else "" for c in arr]
        return _decode_h5_strings(arr) if arr.dtype.kind in ("S", "O") else arr
    obj = grp[col]
    if isinstance(obj, h5py.Group) and "categories" in obj and "codes" in obj:
        cats = _decode_h5_strings(obj["categories"][:])
        codes = obj["codes"][:]
        return [cats[c] if c >= 0 else "" for c in codes]
    arr = obj[:]
    if "__categories" in grp and col in grp["__categories"]:
        cats = _decode_h5_strings(grp["__categories"][col][:])
        return [cats[int(c)] if int(c) >= 0 else "" for c in arr]
    return _decode_h5_strings(arr) if arr.dtype.kind in ("S", "O") else arr


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q_ord = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty_like(q_ord)
    q[order] = np.clip(q_ord, 0.0, 1.0)
    return q


def _pseudobulks_dense(mat: np.ndarray, target_S: float, k_pb: int, rng: np.random.Generator) -> np.ndarray:
    n_pb = len(mat) // k_pb
    if n_pb < 1:
        return np.zeros((0, mat.shape[1]), dtype=np.float32)
    perm = rng.permutation(len(mat))[: n_pb * k_pb].reshape(n_pb, k_pb)
    pbs = np.zeros((n_pb, mat.shape[1]), dtype=np.float32)
    for m in range(n_pb):
        svec = mat[perm[m]].sum(axis=0).astype(np.float64)
        tot = max(float(svec.sum()), 1.0)
        pbs[m] = np.log1p(svec * (target_S / tot)).astype(np.float32)
    return pbs


def _wilcoxon_stats(trt_pbs: np.ndarray, ctrl_pbs: np.ndarray) -> tuple[float, int, np.ndarray, np.ndarray]:
    """Compute two-sided Mann-Whitney U test over expressed genes (non-constant across pooled PBs)."""
    pooled = np.vstack([trt_pbs, ctrl_pbs])
    active_cols = np.where((pooled > 0).mean(axis=0) >= 0.05)[0]
    G = trt_pbs.shape[1]
    q_full = np.ones(G, dtype=np.float32)
    stat_full = np.zeros(G, dtype=np.float32)
    if len(active_cols) == 0:
        return 0.0, 0, q_full, stat_full

    _, p_mw = stats.mannwhitneyu(trt_pbs[:, active_cols], ctrl_pbs[:, active_cols], axis=0, alternative="two-sided")
    p_mw = np.nan_to_num(p_mw, nan=1.0)
    q_sub = _bh_fdr(p_mw)
    q_full[active_cols] = np.clip(q_sub, 1e-12, 1.0).astype(np.float32)
    stat_full[active_cols] = (-np.log10(np.clip(q_sub, 1e-12, 1.0))).astype(np.float32)

    n_sig = int((q_sub < 0.05).sum())
    top10 = np.sort(stat_full[active_cols])[::-1][: min(10, len(active_cols))]
    w_score = float(np.mean(top10)) if len(top10) > 0 else 0.0
    return w_score, n_sig, q_full, stat_full


def _lookup_sciplex_smiles(drug_names: list[str], tahoe_name_to_smiles: dict[str, str]) -> dict[str, str]:
    cache_path = DATA_DIR / "sciplex_smiles_cache.json"
    cache: dict[str, str] = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}

    updated = False
    for raw_name in drug_names:
        if raw_name in cache:
            continue
        low = raw_name.strip().lower()
        clean = re.sub(r"\s*\([^)]*\)", "", raw_name).strip()
        if low in tahoe_name_to_smiles:
            cache[raw_name] = tahoe_name_to_smiles[low]
            updated = True
            continue
        if clean.lower() in tahoe_name_to_smiles:
            cache[raw_name] = tahoe_name_to_smiles[clean.lower()]
            updated = True
            continue

        resolved = ""
        for query in [clean, raw_name]:
            if not query:
                continue
            url = (
                "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
                f"{urllib.parse.quote(query)}/property/CanonicalSMILES,ConnectivitySMILES/JSON"
            )
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "FlashCellGemma/1.0"})
                with urllib.request.urlopen(req, timeout=8) as r:
                    obj = json.loads(r.read().decode("utf-8"))
                props = obj["PropertyTable"]["Properties"][0]
                smi = props.get("CanonicalSMILES") or props.get("ConnectivitySMILES") or ""
                if smi:
                    resolved = str(smi).strip()
                    break
            except Exception:
                continue
        cache[raw_name] = resolved
        updated = True

    if updated:
        cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    return cache


def load_official_holdouts() -> dict[str, Any]:
    """Load strict 4-line State-Replogle-Filtered, global PIE_splits, SciPlex, and Norman SFT-train sets."""
    import pandas as pd

    replogle_splits: dict[str, set[str]] = {}
    all_srf_genes: set[str] = set()
    for cell in ["k562", "rpe1", "hepg2", "jurkat"]:
        t = tomllib.loads((OFFICIAL_DIR / "State-Replogle-Filtered" / f"{cell}.toml").read_text(encoding="utf-8"))
        test_genes = {g.upper() for g in t.get("fewshot", {}).get(f"replogle.{cell}", {}).get("test", [])}
        replogle_splits[cell] = test_genes
        all_srf_genes.update(test_genes)

    for folder in ("k562ess", "rpe1"):
        td = pq.read_table(DATA_DIR / "replogle" / folder / "perturbation_deltas.parquet", columns=["__index_level_0__"])
        all_srf_genes.update(str(x).upper() for x in td.column("__index_level_0__").to_pylist())

    for fn in ("k562", "rpe1"):
        pie_r = json.loads((OFFICIAL_DIR / "PIE_splits" / "replogle_wdataset" / "unseen_pert" / fn / "test.json").read_text(encoding="utf-8"))
        for vlist in pie_r.values():
            all_srf_genes.update(str(g).upper() for g in vlist)

    global_4line = set.intersection(*(replogle_splits[c] for c in ["k562", "rpe1", "hepg2", "jurkat"]))
    srf_any_line_train = all_srf_genes - global_4line

    # Load Norman 2019 official train perturbations & constituent genes (from P1 split registry)
    p1_data = ROOT / "papers" / "01-residual-vs-capacity" / "data"
    norm_sp = json.loads((p1_data / "norman_crispra_splits.json").read_text(encoding="utf-8"))
    norm_cond = pd.read_csv(p1_data / "norman_crispra_conditions.csv")
    norm_train_perts = {str(x).upper() for x in norm_cond.iloc[norm_sp["norman_both_unseen"]["train"]]["pert"]}
    norm_train_constituents = {p.strip().upper() for x in norm_train_perts for p in x.split("+")}
    norm_both_unseen_test = {str(x).upper() for x in norm_cond.iloc[norm_sp["norman_both_unseen"]["test"]]["pert"]}
    norm_one_seen_test = {str(x).upper() for x in norm_cond.iloc[norm_sp["norman_one_seen"]["test"]]["pert"]}

    replogle_train = srf_any_line_train | norm_train_constituents

    pie_tahoe = json.loads((OFFICIAL_DIR / "PIE_splits" / "tahoe_wdataset" / "unseen_pert" / "test.json").read_text(encoding="utf-8"))
    tahoe_a549_unseen_drugs = {x.rsplit("_", 1)[0].strip() for x in pie_tahoe.get("tahoe.CVCL_0023", [])}
    global_pie_unseen_drugs = set.intersection(*({x.rsplit("_", 1)[0].strip() for x in vlist} for vlist in pie_tahoe.values() if vlist))

    sc_cache = json.loads((DATA_DIR / "sciplex_smiles_cache.json").read_text(encoding="utf-8")) if (DATA_DIR / "sciplex_smiles_cache.json").exists() else {}
    sciplex_all_smiles = {str(v).strip() for v in sc_cache.values() if v}
    sciplex_all_names = {re.sub(r"\s*\([^)]*\)", "", str(k)).strip().lower() for k in sc_cache} | {str(k).strip().lower() for k in sc_cache}

    dm = pq.read_table(DATA_DIR / "tahoe_slice" / "metadata" / "drug_metadata.parquet")
    tahoe_smiles_by_drug: dict[str, str] = {}
    tahoe_name_to_smiles: dict[str, str] = {}
    sft_train_smiles: set[str] = set()
    sft_train_drug_names: set[str] = set()
    for dr, sm in zip(dm.column("drug").to_pylist(), dm.column("canonical_smiles").to_pylist()):
        if not dr or not sm:
            continue
        drs, sms = str(dr).strip(), str(sm).strip()
        tahoe_smiles_by_drug[drs] = sms
        tahoe_name_to_smiles[drs.lower()] = sms
        if drs not in global_pie_unseen_drugs:
            sft_train_smiles.add(sms)
            sft_train_drug_names.add(drs.lower())

    return {
        "replogle_test": replogle_splits,
        "global_4line_holdout": global_4line,
        "srf_any_line_train": srf_any_line_train,
        "replogle_train_genes": replogle_train,
        "norman_train_perts": norm_train_perts,
        "norman_train_constituents": norm_train_constituents,
        "norman_both_unseen_test": norm_both_unseen_test,
        "norman_one_seen_test": norm_one_seen_test,
        "tahoe_a549_unseen_drugs": tahoe_a549_unseen_drugs,
        "global_pie_unseen_drugs": global_pie_unseen_drugs,
        "sciplex_all_smiles": sciplex_all_smiles,
        "sciplex_all_names": sciplex_all_names,
        "tahoe_smiles_by_drug": tahoe_smiles_by_drug,
        "tahoe_name_to_smiles": tahoe_name_to_smiles,
        "sft_train_smiles": sft_train_smiles,
        "sft_train_drug_names": sft_train_drug_names,
    }


def build_tahoe_a549_unseen(
    tahoe_genes: list[str],
    mean_deltas: dict[str, float],
    tahoe_ctrl_obj: dict[str, Any],
    holdouts: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Extract global PIE-unseen Tahoe A549 (CVCL_0023) conditions disjoint from SciPlex & SFT train."""
    smiles_by_drug = holdouts["tahoe_smiles_by_drug"]
    global_unseen = holdouts["global_pie_unseen_drugs"]
    sft_train_smiles = holdouts["sft_train_smiles"]
    sciplex_smiles = holdouts["sciplex_all_smiles"]
    sciplex_names = holdouts["sciplex_all_names"]

    ctrl_cells_raw = np.array([c["expression"] for c in tahoe_ctrl_obj["cells"]], dtype=np.float32)
    clean_genes, keep_mask = _select_expressed_clean_genes(tahoe_genes, ctrl_cells_raw)
    ctrl_cells = ctrl_cells_raw[:, keep_mask].astype(np.float32)
    # Strict disjoint split of 100 cached Tahoe vehicle cells: [:50] prompt & 10x5-cell M=10 replicates, [50:75] eval pop
    ctrl_mean = ctrl_cells[:50].mean(axis=0).astype(np.float32)
    ctrl_std = ctrl_cells[:50].std(axis=0).astype(np.float32)
    ctrl_cells_m10 = ctrl_cells[:50].reshape(10, 5, -1).mean(axis=1).astype(np.float32)
    ctrl_pop_eval = ctrl_cells[50:75].astype(np.float32)

    md_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    md_vec = np.array([md_upper.get(g, 0.0) for g in clean_genes], dtype=np.float32)
    base_cond = np.maximum(0.0, ctrl_mean + md_vec).astype(np.float32)

    G = len(clean_genes)
    gene_to_idx = {g: i for i, g in enumerate(clean_genes)}
    prompt_prefix_ready = False
    conditions: list[dict[str, Any]] = []
    block = 62710

    for sh in [0, 1, 2, 3]:
        shard_path = DATA_DIR / "tahoe_slice" / "metadata" / "pseudobulk_differential_expression" / f"train-0000{sh}-of-01026.parquet"
        if not shard_path.exists():
            continue
        tbl = pq.read_table(
            shard_path,
            columns=["gene_name", "log2FoldChange", "stat", "padj", "Cell_ID_Cellosaur", "drug", "concentration", "concentration_unit"],
        )
        n_blocks = tbl.num_rows // block
        block0_genes = [str(g).upper() for g in tbl.column("gene_name").slice(0, block).to_pylist()]
        src_arr = np.asarray([i for i, gu in enumerate(block0_genes) if gu in gene_to_idx], dtype=np.int64)
        dst_arr = np.asarray([gene_to_idx[block0_genes[i]] for i in src_arr], dtype=np.int64)

        lfc_col = tbl.column("log2FoldChange").to_numpy(zero_copy_only=False)
        stat_col = tbl.column("stat").to_numpy(zero_copy_only=False)
        padj_col = tbl.column("padj").to_numpy(zero_copy_only=False)
        drugs_col, cells_col, concs_col, units_col = (
            tbl.column("drug"), tbl.column("Cell_ID_Cellosaur"), tbl.column("concentration"), tbl.column("concentration_unit")
        )

        for b in range(n_blocks):
            row0 = b * block
            cell_id = str(cells_col[row0].as_py())
            if cell_id != "CVCL_0023":
                continue
            dr_name = str(drugs_col[row0].as_py()).strip()
            clean_low = re.sub(r"\s*\([^)]*\)", "", dr_name).strip().lower()
            if dr_name not in global_unseen:
                continue
            smiles = smiles_by_drug.get(dr_name, "")
            if (
                not smiles
                or smiles in sft_train_smiles
                or smiles in sciplex_smiles
                or dr_name.lower() in sciplex_names
                or clean_low in sciplex_names
            ):
                continue

            conc_val = float(concs_col[row0].as_py() or 0.05)
            unit_str = str(units_col[row0].as_py() or "uM")
            sl = slice(row0, row0 + block)
            lfc_full = np.zeros(G, dtype=np.float32)
            stat_full = np.zeros(G, dtype=np.float32)
            padj_full = np.ones(G, dtype=np.float32)

            lfc_full[dst_arr] = np.clip(np.nan_to_num(lfc_col[sl][src_arr], nan=0.0), -6.0, 6.0)
            stat_full[dst_arr] = np.nan_to_num(stat_col[sl][src_arr], nan=0.0)
            padj_full[dst_arr] = np.clip(np.nan_to_num(padj_col[sl][src_arr], nan=1.0), 1e-12, 1.0)
            sig_mask = padj_full < 0.05
            n_sig = int(sig_mask.sum())
            if n_sig < 100:
                continue

            # Pure unperturbed A549 control + real differential shift (NO 0.5*log1p(baseMean) leak!)
            true_expr = np.log1p(np.maximum(np.expm1(ctrl_mean) * np.power(2.0, lfc_full), 0.0)).astype(np.float32)
            w_approx = float(np.sort(-np.log10(padj_full))[::-1][:10].mean())

            pert_text = (
                f"Drug name: {dr_name}\n"
                f"Drug SMILES: {smiles}\n"
                f"Concentration: {conc_val:g} {unit_str}\n"
                f"Cell name: CVCL_0023"
            )
            conditions.append({
                "modality": "Chemical",
                "dataset": "tahoe",
                "cell_line": "A549 (CVCL_0023)",
                "perturbation": dr_name,
                "canonical_id": smiles,
                "dose_uM": conc_val,
                "holdout_tier": "tahoe_global_pie_unseen",
                "n_sig_fdr05": n_sig,
                "wilcoxon_score": w_approx,
                "l2_delta": float(np.linalg.norm(true_expr - ctrl_mean)),
                "prompt": build_prompt(pert_text, clean_genes, ctrl_mean, base_cond),
                "pert_text": pert_text,
                "genes_override": clean_genes,
                "ctrl_expr": ctrl_mean,
                "ctrl_std": ctrl_std,
                "ctrl_cells_m10": ctrl_cells_m10,
                "ctrl_pop_eval": ctrl_pop_eval,
                "baseline": base_cond,
                "true_expr": true_expr,
                "sig_mask": sig_mask,
                "abs_stat": np.abs(stat_full).astype(np.float32),
            })
            _ = prompt_prefix_ready
    return conditions, clean_genes


def build_sciplex_a549_active_and_inert(
    sciplex_genes: list[str],
    sciplex_md: dict[str, float],
    holdouts: dict[str, Any],
    seed: int = 77,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract dose-matched Active & verified 0-DEG Inert SciPlex 3 perturbations strictly within A549."""
    rng = np.random.default_rng(seed)
    md_upper = {k.upper(): float(v) for k, v in sciplex_md.items()}
    sciplex_set = set(sciplex_genes)
    sft_train_smiles = holdouts["sft_train_smiles"]
    sft_train_names = holdouts["sft_train_drug_names"]

    with h5py.File(CACHE_DIR / "srivatsan_2020_sciplex3.h5ad", "r") as f:
        cell_lines = _read_h5ad_col(f["obs"], "cell_line")
        perts = _read_h5ad_col(f["obs"], "perturbation")
        doses_nm = np.asarray(_read_h5ad_col(f["obs"], "dose_value"), dtype=np.float64)
        var_syms = [g.upper() for g in _read_h5ad_col(f["var"], "gene_symbol")]

        # Align SciPlex genes to CellGemma sciplex decoder gene space
        vmap = {}
        for i, g in enumerate(var_syms):
            if g in sciplex_set and g not in vmap:
                vmap[g] = i
        eval_genes = [g for g in sciplex_genes if g in vmap]
        keep_cols = np.array([vmap[g] for g in eval_genes], dtype=np.int64)
        G = len(eval_genes)

        ctrl_rows = np.array(
            [i for i, (cl, pt) in enumerate(zip(cell_lines, perts)) if cl == "A549" and pt.lower() in ("control", "vehicle", "dmso")],
            dtype=np.int64,
        )
        by_cond: dict[tuple[str, float], list[int]] = {}
        for i, (cl, pt, dn) in enumerate(zip(cell_lines, perts, doses_nm)):
            if cl != "A549" or pt.lower() in ("control", "vehicle", "dmso") or np.isnan(dn) or dn <= 0:
                continue
            by_cond.setdefault((pt.strip(), round(float(dn) / 1000.0, 4)), []).append(i)

        # Load A549 rows cleanly from sparse CSR
        indptr = f["X"]["indptr"][:]
        n_obs = len(indptr) - 1
        X_csr = sparse.csr_matrix(
            (f["X"]["data"][:], f["X"]["indices"][:], indptr),
            shape=(n_obs, len(var_syms)),
        )

        rng.shuffle(ctrl_rows)
        half = min(len(ctrl_rows) // 2, 1200)
        X_ctrl_prompt = X_csr[np.sort(ctrl_rows[:half])][:, keep_cols].toarray().astype(np.float32)
        X_ctrl_eval = X_csr[np.sort(ctrl_rows[half : 2 * half])][:, keep_cols].toarray().astype(np.float32)

        # Normalize to Table M.4 SciPlex 3 k=10, S=1,063 and filter OR/KRTAP/unexpressed genes
        ctrl_pbs_prompt_raw = _pseudobulks_dense(X_ctrl_prompt, target_S=1063.0, k_pb=10, rng=rng)
        ctrl_pbs_eval_raw = _pseudobulks_dense(X_ctrl_eval, target_S=1063.0, k_pb=10, rng=rng)
        eval_genes_clean, keep_mask = _select_expressed_clean_genes(eval_genes, ctrl_pbs_prompt_raw)
        keep_cols = keep_cols[keep_mask]
        eval_genes = eval_genes_clean
        ctrl_pbs_prompt = ctrl_pbs_prompt_raw[:, keep_mask].astype(np.float32)
        ctrl_pbs_eval = ctrl_pbs_eval_raw[:, keep_mask].astype(np.float32)
        ctrl_mean = ctrl_pbs_prompt.mean(axis=0).astype(np.float32)
        ctrl_std = ctrl_pbs_prompt.std(axis=0).astype(np.float32)
        ctrl_cells_m10 = ctrl_pbs_prompt[:10].astype(np.float32)
        ctrl_pop_eval = ctrl_pbs_eval[:25].astype(np.float32)
        md_vec = np.array([md_upper.get(g, 0.0) for g in eval_genes], dtype=np.float32)
        base_cond = np.maximum(0.0, ctrl_mean + md_vec).astype(np.float32)

        cand_items = [(k, r) for k, r in sorted(by_cond.items()) if len(r) >= 40 and k[1] in (0.1, 1.0, 10.0)]
        unique_drugs = sorted({k[0] for k, _ in cand_items})
        smiles_map = _lookup_sciplex_smiles(unique_drugs, holdouts["tahoe_name_to_smiles"])

        active_out: list[dict[str, Any]] = []
        inert_out: list[dict[str, Any]] = []

        for (dr_name, dose_uM), row_list in cand_items:
            smiles = smiles_map.get(dr_name, "").strip()
            clean_low = re.sub(r"\s*\([^)]*\)", "", dr_name).strip().lower()
            if not smiles or smiles in sft_train_smiles or dr_name.lower() in sft_train_names or clean_low in sft_train_names:
                continue

            sub_rows = np.sort(np.asarray(row_list[:120], dtype=np.int64))
            X_trt = X_csr[sub_rows][:, keep_cols].toarray().astype(np.float32)
            trt_pbs = _pseudobulks_dense(X_trt, target_S=1063.0, k_pb=10, rng=rng)
            if len(trt_pbs) < 4:
                continue

            w_sc, n_sig, q_full, stat_full = _wilcoxon_stats(trt_pbs, ctrl_pbs_eval)
            trt_mean = trt_pbs.mean(axis=0).astype(np.float32)
            l2_d = float(np.linalg.norm(trt_mean - ctrl_mean))
            sig_mask = q_full < 0.05

            pert_text = (
                f"Drug name: {dr_name}\n"
                f"Drug SMILES: {smiles}\n"
                f"Concentration: {dose_uM:g} uM\n"
                f"Cell name: A549"
            )
            rec = {
                "modality": "Chemical",
                "dataset": "sciplex",
                "cell_line": "A549",
                "perturbation": f"{dr_name}@{dose_uM:g}uM",
                "canonical_id": smiles,
                "dose_uM": dose_uM,
                "holdout_tier": "sciplex3_in_corpus_assay_ref",
                "n_sig_fdr05": n_sig,
                "wilcoxon_score": w_sc,
                "l2_delta": l2_d,
                "prompt": build_prompt(pert_text, eval_genes, ctrl_mean, base_cond),
                "pert_text": pert_text,
                "genes_override": eval_genes,
                "ctrl_expr": ctrl_mean,
                "ctrl_std": ctrl_std,
                "ctrl_cells_m10": ctrl_cells_m10,
                "ctrl_pop_eval": ctrl_pop_eval,
                "baseline": base_cond,
                "true_expr": trt_mean,
                "sig_mask": sig_mask,
                "abs_stat": (stat_full + np.abs(trt_mean - ctrl_mean)).astype(np.float32),
            }
            if n_sig >= 15 and w_sc >= 2.5:
                active_out.append(rec)
            elif n_sig == 0 and w_sc < 1.5:
                inert_out.append(rec)

    return active_out, inert_out


def build_replogle_active(
    cell_key: str,
    decoder_genes: list[str],
    mean_deltas: dict[str, float],
    kg_sentences: dict[str, str],
    holdouts: dict[str, Any],
    controls_sample_k562: dict[str, Any] | None = None,
    seed: int = 101,
) -> list[dict[str, Any]]:
    """Extract strong held-out CRISPRi knockdowns strictly from State-Replogle-Filtered *.toml test splits."""
    rng = np.random.default_rng(seed)
    folder = "k562ess" if cell_key == "k562" else "rpe1"
    pb_path = DATA_DIR / "replogle" / folder / "pseudobulks.h5ad"
    deltas_path = DATA_DIR / "replogle" / folder / "perturbation_deltas.parquet"
    padj_path = DATA_DIR / "replogle" / folder / "de_padj.parquet"

    allowed_test = holdouts["replogle_test"][cell_key]
    global_4line = holdouts["global_4line_holdout"]
    sft_train = holdouts["replogle_train_genes"]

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

    dec_set = {g.upper() for g in decoder_genes}
    var_map = {g.upper(): i for i, g in enumerate(var_genes)}

    t_delta = pq.read_table(deltas_path)
    t_padj = pq.read_table(padj_path)
    idx_col = "__index_level_0__" if "__index_level_0__" in t_delta.column_names else t_delta.column_names[-1]
    pert_names = [str(x).upper() for x in t_delta.column(idx_col).to_pylist()]
    gene_cols_raw = [c for c in t_delta.column_names if c != idx_col and c.upper() in dec_set and c.upper() in var_map]
    eval_genes_raw = [c.upper() for c in gene_cols_raw]
    var_idxs_raw = np.array([var_map[g] for g in eval_genes_raw], dtype=np.int64)

    ctrl_pbs_raw = ctrl_log[:, var_idxs_raw]
    if cell_key == "k562" and controls_sample_k562 is not None:
        cs_map = {g.upper(): i for i, g in enumerate(controls_sample_k562["genes"])}
        cs_mat_raw = np.array([c["expression"] for c in controls_sample_k562["cells"]], dtype=np.float32)
        cs_aligned_raw = np.column_stack(
            [cs_mat_raw[:, cs_map[g]] if g in cs_map else np.zeros(len(cs_mat_raw), dtype=np.float32) for g in eval_genes_raw]
        ).astype(np.float32)
        eval_genes, keep_mask = _select_expressed_clean_genes(eval_genes_raw, cs_aligned_raw[:50])
        gene_cols = [c for c, k in zip(gene_cols_raw, keep_mask) if k]
        cs_aligned = cs_aligned_raw[:, keep_mask].astype(np.float32)
        ctrl_mean = cs_aligned[:50].mean(axis=0).astype(np.float32)
        ctrl_std = cs_aligned[:50].std(axis=0).astype(np.float32)
        ctrl_cells_m10 = cs_aligned[:50].reshape(10, 5, -1).mean(axis=1).astype(np.float32)
        ctrl_pop_eval = cs_aligned[50:75].astype(np.float32)
    else:
        eval_genes, keep_mask = _select_expressed_clean_genes(eval_genes_raw, ctrl_pbs_raw[:25])
        gene_cols = [c for c, k in zip(gene_cols_raw, keep_mask) if k]
        ctrl_pbs_aligned = ctrl_pbs_raw[:, keep_mask].astype(np.float32)
        ctrl_mean = ctrl_pbs_aligned[:25].mean(axis=0).astype(np.float32)
        ctrl_std = ctrl_pbs_aligned[:25].std(axis=0).astype(np.float32)
        ctrl_cells_m10 = ctrl_pbs_aligned[:10].astype(np.float32)
        ctrl_pop_eval = ctrl_pbs_aligned[25:50].astype(np.float32)

    md_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
    md_vec = np.array([md_upper.get(g, 0.0) for g in eval_genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_mean + md_vec).astype(np.float32)

    delta_mat = np.nan_to_num(
        np.column_stack([t_delta.column(c).to_numpy(zero_copy_only=False) for c in gene_cols]).astype(np.float32), nan=0.0
    )
    padj_mat = np.nan_to_num(
        np.column_stack([t_padj.column(c).to_numpy(zero_copy_only=False) for c in gene_cols]).astype(np.float32), nan=1.0
    )
    kg_upper = {k.upper(): v.strip() for k, v in kg_sentences.items()}

    candidates = [
        i for i, p in enumerate(pert_names)
        if p in global_4line and p not in sft_train and p in kg_upper and not ARTIFACT_GENE_RE.match(p)
    ]
    n_sigs = (padj_mat[candidates] < 0.05).sum(axis=1)
    ordered = [candidates[j] for j in np.where(n_sigs >= 150)[0]]
    rng.shuffle(ordered)

    cell_label = "K562" if cell_key == "k562" else "RPE1"
    out: list[dict[str, Any]] = []
    for r_idx in ordered[:45]:
        tg = pert_names[r_idx]
        d_vec = delta_mat[r_idx]
        p_vec = padj_mat[r_idx]
        true_expr = np.maximum(0.0, ctrl_mean + d_vec).astype(np.float32)
        sig_mask = p_vec < 0.05
        w_approx = float(np.sort(-np.log10(np.clip(p_vec, 1e-12, 1.0)))[::-1][:10].mean())
        pert_text = f"Gene knockdown: {kg_upper[tg]}\nCell name: {cell_label}"
        out.append({
            "modality": "Genetic",
            "dataset": cell_key,
            "cell_line": cell_label,
            "perturbation": tg,
            "canonical_id": tg,
            "dose_uM": 0.0,
            "holdout_tier": "global_4line_unseen",
            "n_sig_fdr05": int(sig_mask.sum()),
            "wilcoxon_score": w_approx,
            "l2_delta": float(np.linalg.norm(true_expr - ctrl_mean)),
            "prompt": build_prompt(pert_text, eval_genes, ctrl_mean, baseline),
            "pert_text": pert_text,
            "genes_override": eval_genes,
            "ctrl_expr": ctrl_mean,
            "ctrl_std": ctrl_std,
            "ctrl_cells_m10": ctrl_cells_m10,
            "ctrl_pop_eval": ctrl_pop_eval,
            "baseline": baseline,
            "true_expr": true_expr,
            "sig_mask": sig_mask,
            "abs_stat": (-np.log10(np.clip(p_vec, 1e-12, 1.0)) + np.abs(true_expr - ctrl_mean)).astype(np.float32),
        })
    return out


def build_replogle_k562_real_inert(
    decoder_genes: list[str],
    mean_deltas: dict[str, float],
    kg_sentences: dict[str, str],
    holdouts: dict[str, Any],
    seed: int = 303,
) -> list[dict[str, Any]]:
    """Extract REAL measured 0-DEG & Wilcoxon < 1.96 K562 knockdowns strictly outside 4-line SRF train."""
    rng = np.random.default_rng(seed)
    global_4line = holdouts["global_4line_holdout"]
    sft_train = holdouts["replogle_train_genes"]
    dec_set = {g.upper() for g in decoder_genes}
    kg_upper = {k.upper(): v.strip() for k, v in kg_sentences.items()}

    with h5py.File(CACHE_DIR / "replogle_2022_k562_essential.h5ad", "r") as f:
        obs_genes = [g.upper() for g in _read_h5ad_col(f["obs"], "gene")]
        var_names = [g.upper() for g in _read_h5ad_col(f["var"], "gene_name")]
        vmap = {}
        for i, g in enumerate(var_names):
            if g in dec_set and g not in vmap:
                vmap[g] = i
        eval_genes_raw = [g for g in decoder_genes if g in vmap]
        keep_cols_raw = np.array([vmap[g] for g in eval_genes_raw], dtype=np.int64)

        nt_idx = np.sort(rng.choice([i for i, g in enumerate(obs_genes) if g == "NON-TARGETING"], size=360, replace=False))
        X = f["X"]
        X_nt_raw = X[nt_idx, :][:, keep_cols_raw].astype(np.float32)
        ctrl_pbs_raw = _pseudobulks_dense(X_nt_raw, target_S=12142.0, k_pb=3, rng=rng)  # (120, G_raw)
        eval_genes, keep_mask = _select_expressed_clean_genes(eval_genes_raw, ctrl_pbs_raw[:50])
        keep_cols = keep_cols_raw[keep_mask]
        ctrl_pbs_all = ctrl_pbs_raw[:, keep_mask].astype(np.float32)
        ctrl_pbs_prompt = ctrl_pbs_all[:50]
        ctrl_pbs_eval = ctrl_pbs_all[50:]
        ctrl_mean = ctrl_pbs_prompt.mean(axis=0).astype(np.float32)
        ctrl_std = ctrl_pbs_prompt.std(axis=0).astype(np.float32)
        ctrl_cells_m10 = ctrl_pbs_prompt[:10].astype(np.float32)
        ctrl_pop_eval = ctrl_pbs_eval[:25].astype(np.float32)

        md_upper = {k.upper(): float(v) for k, v in mean_deltas.items()}
        md_vec = np.array([md_upper.get(g, 0.0) for g in eval_genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_mean + md_vec).astype(np.float32)

        by_g: dict[str, list[int]] = {}
        for i, g in enumerate(obs_genes):
            if g != "NON-TARGETING" and g not in sft_train and g in kg_upper and not ARTIFACT_GENE_RE.match(g):
                by_g.setdefault(g, []).append(i)
        cand_g = sorted([g for g, rows in by_g.items() if len(rows) >= 9])

        all_rows, slices = [], []
        pos = 0
        for g in cand_g:
            r = np.sort(np.asarray(by_g[g][:90], dtype=np.int64))
            all_rows.append(r)
            slices.append((g, pos, pos + len(r)))
            pos += len(r)
        cat = np.concatenate(all_rows)
        ord_idx = np.argsort(cat)
        inv = np.empty_like(ord_idx)
        inv[ord_idx] = np.arange(len(ord_idx))
        X_sub = X[cat[ord_idx], :][:, keep_cols].astype(np.float32)[inv]

        inert_out: list[dict[str, Any]] = []
        for tg, s, e in slices:
            pbs = _pseudobulks_dense(X_sub[s:e], target_S=12142.0, k_pb=3, rng=rng)
            if len(pbs) < 3:
                continue

            w_sc, n_sig, _, _ = _wilcoxon_stats(pbs, ctrl_pbs_eval)
            if n_sig != 0 or w_sc >= 1.96:
                continue

            trt_mean = pbs.mean(axis=0).astype(np.float32)
            pert_text = f"Gene knockdown: {kg_upper[tg]}\nCell name: K562"
            inert_out.append({
                "modality": "Genetic",
                "dataset": "k562",
                "cell_line": "K562",
                "perturbation": tg,
                "canonical_id": tg,
                "dose_uM": 0.0,
                "holdout_tier": "global_4line_unseen" if tg in global_4line else "outside_4line_corpus",
                "n_sig_fdr05": 0,
                "wilcoxon_score": w_sc,
                "l2_delta": float(np.linalg.norm(trt_mean - ctrl_mean)),
                "prompt": build_prompt(pert_text, eval_genes, ctrl_mean, baseline),
                "pert_text": pert_text,
                "genes_override": eval_genes,
                "ctrl_expr": ctrl_mean,
                "ctrl_std": ctrl_std,
                "ctrl_cells_m10": ctrl_cells_m10,
                "ctrl_pop_eval": ctrl_pop_eval,
                "baseline": baseline,
                "true_expr": trt_mean,
                "sig_mask": np.zeros(len(eval_genes), dtype=bool),
                "abs_stat": np.abs(trt_mean - ctrl_mean).astype(np.float32),
            })

    inert_out.sort(key=lambda x: x["wilcoxon_score"])
    return inert_out


def build_norman_crispra_active(
    norman_genes: list[str],
    norman_md: dict[str, float],
    kg_sentences: dict[str, str],
    holdouts: dict[str, Any],
    seed: int = 404,
) -> list[dict[str, Any]]:
    """Extract clean 2-gene Norman K562 CRISPRa combinations stratified into both_unseen vs one_seen."""
    rng = np.random.default_rng(seed)
    srf_any_line_train = holdouts["srf_any_line_train"]
    norm_train_perts = holdouts["norman_train_perts"]
    both_unseen_set = holdouts["norman_both_unseen_test"]
    one_seen_set = holdouts["norman_one_seen_test"]
    excl_genes = {"ARID1A", "PTPN1", "TGFBR2"} | srf_any_line_train
    norm_set = set(norman_genes)
    kg_upper = {k.upper(): v.strip() for k, v in kg_sentences.items()}
    md_upper = {k.upper(): float(v) for k, v in norman_md.items()}

    with h5py.File(CACHE_DIR / "norman_2019_raw.h5ad", "r") as f:
        guides = _read_h5ad_col(f["obs"], "guide_identity", uns=f["uns"])
        var_syms = [x.upper() for x in _read_h5ad_col(f["var"], "gene_symbols", uns=f["uns"])]
        vmap = {}
        for i, g in enumerate(var_syms):
            if g in norm_set and g not in vmap:
                vmap[g] = i
        eval_genes_raw = [g for g in norman_genes if g in vmap]
        keep_cols_raw = np.array([vmap[g] for g in eval_genes_raw], dtype=np.int64)

        indptr = f["X"]["indptr"][:]
        X_csr = sparse.csr_matrix((f["X"]["data"][:], f["X"]["indices"][:], indptr), shape=(len(indptr) - 1, len(var_syms)))

        ctrl_rows = np.array([i for i, g in enumerate(guides) if "negctrl" in g.lower() or "ctrl" in g.lower()], dtype=np.int64)
        rng.shuffle(ctrl_rows)
        c_p_rows = np.sort(ctrl_rows[:150])
        c_e_rows = np.sort(ctrl_rows[150:450])
        ctrl_pbs_prompt_raw = _pseudobulks_dense(X_csr[c_p_rows][:, keep_cols_raw].toarray().astype(np.float32), 12441.0, 3, rng)
        ctrl_pbs_eval_raw = _pseudobulks_dense(X_csr[c_e_rows][:, keep_cols_raw].toarray().astype(np.float32), 12441.0, 3, rng)
        eval_genes, keep_mask = _select_expressed_clean_genes(eval_genes_raw, ctrl_pbs_prompt_raw)
        keep_cols = keep_cols_raw[keep_mask]
        ctrl_pbs_prompt = ctrl_pbs_prompt_raw[:, keep_mask].astype(np.float32)
        ctrl_pbs_eval = ctrl_pbs_eval_raw[:, keep_mask].astype(np.float32)
        ctrl_mean = ctrl_pbs_prompt.mean(axis=0).astype(np.float32)
        ctrl_std = ctrl_pbs_prompt.std(axis=0).astype(np.float32)
        ctrl_cells_m10 = ctrl_pbs_prompt[:10].astype(np.float32)
        ctrl_pop_eval = ctrl_pbs_eval[:25].astype(np.float32)
        md_vec = np.array([md_upper.get(g, 0.0) for g in eval_genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl_mean + md_vec).astype(np.float32)

        by_norm: dict[str, list[int]] = {}
        for i, gid in enumerate(guides):
            tok = gid.split("__")[0]
            parts = sorted(p.strip().upper() for p in tok.split("_") if "CTRL" not in p.upper())
            if len(parts) != 2:
                continue
            pname = "+".join(parts)
            if pname in norm_train_perts:
                continue
            if any(p in excl_genes or p not in kg_upper or ARTIFACT_GENE_RE.match(p) for p in parts):
                continue
            if pname in both_unseen_set or pname in one_seen_set:
                by_norm.setdefault(pname, []).append(i)

        cands_both = [(k, r) for k, r in sorted(by_norm.items()) if k in both_unseen_set and len(r) >= 60]
        cands_one = [(k, r) for k, r in sorted(by_norm.items()) if k not in both_unseen_set and len(r) >= 90]
        rng.shuffle(cands_both)
        rng.shuffle(cands_one)
        cands = cands_both + cands_one

        active_out: list[dict[str, Any]] = []
        for pert_name, rows in cands:
            sub = X_csr[np.sort(np.asarray(rows[:300], dtype=np.int64))][:, keep_cols].toarray().astype(np.float32)
            pbs = _pseudobulks_dense(sub, 12441.0, 3, rng)
            if len(pbs) < 15:
                continue
            w_sc, n_sig, q_full, stat_full = _wilcoxon_stats(pbs, ctrl_pbs_eval)
            if n_sig < 60 or w_sc < 3.7:
                continue
            trt_mean = pbs.mean(axis=0).astype(np.float32)
            parts = pert_name.split("+")
            kg_txt = " + ".join(kg_upper[p] for p in parts)
            pert_text = f"Gene activation: {kg_txt}\nCell name: K562"
            tier = "norman_2gene_both_unseen" if pert_name in both_unseen_set else "norman_2gene_one_seen"
            active_out.append({
                "modality": "Genetic",
                "dataset": "norman",
                "cell_line": "K562",
                "perturbation": pert_name,
                "canonical_id": pert_name,
                "pert_genes": tuple(parts),
                "dose_uM": 0.0,
                "holdout_tier": tier,
                "n_sig_fdr05": n_sig,
                "wilcoxon_score": w_sc,
                "l2_delta": float(np.linalg.norm(trt_mean - ctrl_mean)),
                "prompt": build_prompt(pert_text, eval_genes, ctrl_mean, baseline),
                "pert_text": pert_text,
                "genes_override": eval_genes,
                "ctrl_expr": ctrl_mean,
                "ctrl_std": ctrl_std,
                "ctrl_cells_m10": ctrl_cells_m10,
                "ctrl_pop_eval": ctrl_pop_eval,
                "baseline": baseline,
                "true_expr": trt_mean,
                "sig_mask": q_full < 0.05,
                "abs_stat": (stat_full + np.abs(trt_mean - ctrl_mean)).astype(np.float32),
            })
            if len(active_out) >= 24:
                break
    return active_out


def main() -> None:
    rng = np.random.default_rng(20261202)
    controls_all = load_hf_asset_json("controls_sample.json")
    kg_sentences = load_hf_asset_json("kg_sentences.json")
    tahoe_md = load_hf_asset_json("decoders/tahoe/mean_delta_global.json")
    sciplex_md = load_hf_asset_json("decoders/sciplex/mean_delta_global.json")
    k562_md = load_hf_asset_json("decoders/k562/mean_delta_global.json")
    rpe1_md = load_hf_asset_json("decoders/rpe1/mean_delta_global.json")
    norman_md = load_hf_asset_json("decoders/norman/mean_delta_global.json")

    tahoe_genes = [g.upper() for g in controls_all["tahoe"]["genes"]]
    sciplex_genes = [g.upper() for g in sciplex_md.keys()]
    k562_genes = [g.upper() for g in k562_md.keys()]
    rpe1_genes = [g.upper() for g in rpe1_md.keys()]
    norman_genes = [g.upper() for g in norman_md.keys()]

    holdouts = load_official_holdouts()

    # 1. Chemical A549 Active (Tahoe global PIE unseen + SciPlex3 assay ref) & Chemical A549 Inert (SciPlex3 A549)
    tahoe_act, tahoe_genes_clean = build_tahoe_a549_unseen(tahoe_genes, tahoe_md, controls_all["tahoe"], holdouts)
    sciplex_act, sciplex_in = build_sciplex_a549_active_and_inert(sciplex_genes, sciplex_md, holdouts, seed=77)

    # Disjoint SMILES split for SciPlex3 active first
    sp_act_smiles = sorted({c["canonical_id"] for c in sciplex_act})
    rng.shuffle(sp_act_smiles)
    sp_cal_sm = set(sp_act_smiles[:2])
    sp_test_sm = set(sp_act_smiles[2:])
    sp_cal_act = [c for c in sciplex_act if c["canonical_id"] in sp_cal_sm][:2]
    sp_test_act = [c for c in sciplex_act if c["canonical_id"] in sp_test_sm][:12]

    # Disjoint SMILES split for Tahoe A549 (already strictly disjoint from SciPlex & all 45 Tahoe lines)
    used_sp_sm = sp_cal_sm | sp_test_sm | holdouts["sciplex_all_smiles"]
    tah_smiles = sorted({c["canonical_id"] for c in tahoe_act if c["canonical_id"] not in used_sp_sm})
    rng.shuffle(tah_smiles)
    n_tah_test_needed = 48 - len(sp_test_act)
    n_tah_cal_needed = 24 - len(sp_cal_act)
    # Assign SMILES disjointly between test and cal (multi-dose conditions of same unseen SMILES stay in same split)
    tah_test_pool, tah_cal_pool = [], []
    tah_test_sm, tah_cal_sm = set(), set()
    for sm in tah_smiles:
        rows = [c for c in tahoe_act if c["canonical_id"] == sm]
        if len(tah_test_pool) < n_tah_test_needed:
            tah_test_pool.extend(rows)
            tah_test_sm.add(sm)
        else:
            tah_cal_pool.extend(rows)
            tah_cal_sm.add(sm)
    rng.shuffle(tah_test_pool)
    rng.shuffle(tah_cal_pool)
    tah_test_act = tah_test_pool[:n_tah_test_needed]
    tah_cal_act = tah_cal_pool[:n_tah_cal_needed]

    chem_test_active = tah_test_act + sp_test_act
    chem_cal_active = tah_cal_act + sp_cal_act

    # SciPlex3 A549 Inert (dose-matched within A549, disjoint SMILES from active, train, and cal/test)
    all_act_smiles = {c["canonical_id"] for c in chem_test_active + chem_cal_active}
    in_smiles = sorted({c["canonical_id"] for c in sciplex_in if c["canonical_id"] not in all_act_smiles})
    rng.shuffle(in_smiles)
    in_test_pool, in_cal_pool = [], []
    for sm in in_smiles:
        rows = [c for c in sciplex_in if c["canonical_id"] == sm]
        if len(in_test_pool) < 16 and len(in_cal_pool) >= 12:
            in_test_pool.extend(rows)
        elif len(in_cal_pool) < 12 and len(in_test_pool) >= len(in_cal_pool):
            in_cal_pool.extend(rows)
        elif len(in_test_pool) < 16:
            in_test_pool.extend(rows)
        else:
            in_cal_pool.extend(rows)
    rng.shuffle(in_test_pool)
    rng.shuffle(in_cal_pool)
    chem_test_inert = in_test_pool[:16]
    chem_cal_inert = in_cal_pool[:12]

    # 2. Genetic Active (Replogle K562, Replogle RPE1, Norman 2-gene CRISPRa) & Real Genetic Inert (K562 0-DEG)
    k562_act = build_replogle_active("k562", k562_genes, k562_md, kg_sentences, holdouts, controls_all["k562"], seed=101)
    rpe1_act = build_replogle_active("rpe1", rpe1_genes, rpe1_md, kg_sentences, holdouts, None, seed=102)
    norm_act = build_norman_crispra_active(norman_genes, norman_md, kg_sentences, holdouts, seed=404)
    k562_in = build_replogle_k562_real_inert(k562_genes, k562_md, kg_sentences, holdouts, seed=303)

    # Disjoint HGNC allocation across test vs cal (across K562, RPE1, Norman, and K562 Inert!)
    assert len(k562_in) >= 28, f"Expected >= 28 clean K562 inert controls, got {len(k562_in)}"
    k562_in_genes = {c["canonical_id"] for c in k562_in[:28]}
    gen_test_inert = k562_in[:16]
    gen_cal_inert = k562_in[16:28]
    inert_test_g = {c["canonical_id"] for c in gen_test_inert}
    inert_cal_g = {c["canonical_id"] for c in gen_cal_inert}

    k562_act_clean = [c for c in k562_act if c["canonical_id"] not in k562_in_genes]
    k562_test_act = k562_act_clean[:20]
    k562_test_set = {c["canonical_id"] for c in k562_test_act}

    # Pick RPE1 test avoiding cal inert; then cal sets strictly avoid ALL test HGNCs!
    rpe1_test_act = [c for c in rpe1_act if c["canonical_id"] not in inert_cal_g][:20]
    rpe1_test_set = {c["canonical_id"] for c in rpe1_test_act}

    # Norman 2-gene allocation: unseen constituent genes disjoint across cal & test and Replogle active/inert
    norm_train_const = holdouts["norman_train_constituents"]
    norm_test_act: list[dict[str, Any]] = []
    norm_test_unseen_genes: set[str] = set()
    norm_cal_act: list[dict[str, Any]] = []
    norm_cal_unseen_genes: set[str] = set()
    for c in norm_act:
        pg = set(c["pert_genes"])
        unseen_pg = pg - norm_train_const
        if len(norm_test_act) < 8:
            if not (pg & (norm_cal_unseen_genes | inert_cal_g)):
                norm_test_act.append(c)
                norm_test_unseen_genes.update(unseen_pg)
        elif len(norm_cal_act) < 4:
            if not (pg & (norm_test_unseen_genes | inert_test_g | k562_test_set | rpe1_test_set)):
                norm_cal_act.append(c)
                norm_cal_unseen_genes.update(unseen_pg)

    all_gen_test_ids = k562_test_set | rpe1_test_set | inert_test_g | norm_test_unseen_genes | {c["canonical_id"] for c in norm_test_act}
    k562_cal_act = [c for c in k562_act_clean if c["canonical_id"] not in (all_gen_test_ids | inert_cal_g)][:10]
    rpe1_cal_act = [c for c in rpe1_act if c["canonical_id"] not in (all_gen_test_ids | inert_cal_g)][:10]

    gen_test_active = k562_test_act + rpe1_test_act + norm_test_act
    gen_cal_active = k562_cal_act + rpe1_cal_act + norm_cal_act

    all_selected: list[dict[str, Any]] = []
    for split_tag, is_act, bucket in [
        ("cal", 1, chem_cal_active),
        ("cal", 0, chem_cal_inert),
        ("test", 1, chem_test_active),
        ("test", 0, chem_test_inert),
        ("cal", 1, gen_cal_active),
        ("cal", 0, gen_cal_inert),
        ("test", 1, gen_test_active),
        ("test", 0, gen_test_inert),
    ]:
        for item in bucket:
            ic = dict(item)
            ic["split"] = split_tag
            ic["is_active"] = is_act
            all_selected.append(ic)

    # Disjoint split and negative-control verification assertions
    cal_chem_ids = {c["canonical_id"] for c in chem_cal_active + chem_cal_inert}
    test_chem_ids = {c["canonical_id"] for c in chem_test_active + chem_test_inert}
    cal_gen_ids = {c["canonical_id"] for c in gen_cal_active + gen_cal_inert}
    test_gen_ids = {c["canonical_id"] for c in gen_test_active + gen_test_inert}
    norm_cal_parts = {g for c in norm_cal_act for g in c["pert_genes"]}
    norm_test_parts = {g for c in norm_test_act for g in c["pert_genes"]}
    replogle_only_ids = {c["canonical_id"] for c in (k562_test_act + k562_cal_act + rpe1_test_act + rpe1_cal_act + gen_test_inert + gen_cal_inert)}
    norm_all_pair_ids = {c["canonical_id"] for c in (norm_cal_act + norm_test_act)}

    smiles_train_leak = len((cal_chem_ids | test_chem_ids) & holdouts["sft_train_smiles"])
    tahoe_sciplex_overlap = len(
        {c["canonical_id"] for c in tah_test_act + tah_cal_act} & holdouts["sciplex_all_smiles"]
    )
    hgnc_train_leak = (
        len(replogle_only_ids & holdouts["replogle_train_genes"])
        + len(norm_all_pair_ids & holdouts["norman_train_perts"])
        + len((norm_cal_parts | norm_test_parts) & holdouts["srf_any_line_train"])
    )
    assert smiles_train_leak == 0, f"SMILES SFT train leak: {smiles_train_leak}"
    assert tahoe_sciplex_overlap == 0, f"Tahoe/SciPlex SMILES overlap: {tahoe_sciplex_overlap}"
    assert hgnc_train_leak == 0, f"HGNC SFT train leak: {hgnc_train_leak}"
    assert len(cal_chem_ids & test_chem_ids) == 0, "SMILES cal/test overlap!"
    assert len(cal_gen_ids & test_gen_ids) == 0, "HGNC cal/test overlap!"
    assert len(norm_cal_unseen_genes & norm_test_unseen_genes) == 0, "Norman unseen constituent cal/test overlap!"

    for r in all_selected:
        if r["is_active"] == 0:
            assert r["n_sig_fdr05"] == 0 and r["wilcoxon_score"] < 1.96, f"Non-inert condition: {r['perturbation']}"

    assert len(all_selected) == 200, f"Expected 200 conditions, got {len(all_selected)}"
    assert len(rpe1_test_act) == 20, f"Expected 20 RPE1 test active, got {len(rpe1_test_act)}"

    bundle_path = DATA_DIR / "curated_eval_bundle.pkl"
    with open(bundle_path, "wb") as f:
        pickle.dump({"tahoe_genes": tahoe_genes_clean, "records": all_selected}, f)

    from collections import Counter
    ds_split_counts = Counter((r["split"], r["is_active"], r["dataset"]) for r in all_selected)
    manifest = {
        "seed": 20261202,
        "total_conditions": len(all_selected),
        "sciplex3_split_status": "in_corpus_assay_reference_unreleased_sft_split",
        "counts": {
            "chem_cal_active": len(chem_cal_active),
            "chem_cal_inert": len(chem_cal_inert),
            "chem_test_active": len(chem_test_active),
            "chem_test_inert": len(chem_test_inert),
            "gen_cal_active": len(gen_cal_active),
            "gen_cal_inert": len(gen_cal_inert),
            "gen_test_active": len(gen_test_active),
            "gen_test_inert": len(gen_test_inert),
        },
        "dataset_breakdown": {f"{s}|act={a}|{d}": n for (s, a, d), n in sorted(ds_split_counts.items())},
        "leakage_audit": {
            "smiles_sft_train_leak": smiles_train_leak,
            "tahoe_sciplex_overlap": tahoe_sciplex_overlap,
            "hgnc_sft_train_leak": hgnc_train_leak,
            "smiles_cal_test_intersection": len(cal_chem_ids & test_chem_ids),
            "hgnc_cal_test_intersection": len(cal_gen_ids & test_gen_ids),
            "norman_gene_cal_test_intersection": len(norm_cal_unseen_genes & norm_test_unseen_genes),
            "max_inert_n_sig_fdr05": max(r["n_sig_fdr05"] for r in all_selected if r["is_active"] == 0),
            "max_inert_wilcoxon": round(max(r["wilcoxon_score"] for r in all_selected if r["is_active"] == 0), 4),
        },
        "conditions": [
            {
                "idx": idx,
                "split": r["split"],
                "is_active": r["is_active"],
                "modality": r["modality"],
                "dataset": r["dataset"],
                "cell_line": r["cell_line"],
                "perturbation": r["perturbation"],
                "dose_uM": r["dose_uM"],
                "holdout_tier": r["holdout_tier"],
                "n_sig_fdr05": r["n_sig_fdr05"],
                "wilcoxon_score": round(r["wilcoxon_score"], 4),
                "l2_delta": round(r["l2_delta"], 4),
            }
            for idx, r in enumerate(all_selected)
        ],
    }
    (RESULTS_DIR / "eval_split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved {len(all_selected)} SFT-clean, cell-line/dose-matched conditions -> {bundle_path}")
    print("Split counts:", manifest["counts"])
    print("Dataset breakdown:", manifest["dataset_breakdown"])
    print("Leakage audit:", manifest["leakage_audit"])


if __name__ == "__main__":
    main()
