"""Map all 19,881 extended HGNC gene tokens, sign tokens, and 13 ExpressionDecoder parameters."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
HF_DIR = ROOT / "shared" / "hf_assets"
PAPER_DIR = ROOT
RESULTS_DIR = PAPER_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Exact Table M.4 metadata from DeepMind CellGemma Technical Report (p. 31)
TABLE_M4: dict[str, dict] = {
    "tahoe": {
        "dataset_label": "Tahoe-100M",
        "modality": "Chemical",
        "assay_type": "scRNA-seq (split-pool)",
        "pseudobulk_k": 20,
        "target_library_depth_S": 1543.0,
        "is_prenormalized_or_bulk": 0,
        "qc_threshold": "Wilcoxon >= 4.2",
    },
    "emeraldbay": {
        "dataset_label": "EmeraldBay",
        "modality": "Chemical",
        "assay_type": "scRNA-seq",
        "pseudobulk_k": 20,
        "target_library_depth_S": 1988.0,
        "is_prenormalized_or_bulk": 0,
        "qc_threshold": "Wilcoxon >= 3.0",
    },
    "sciplex": {
        "dataset_label": "SciPlex 3",
        "modality": "Chemical",
        "assay_type": "scRNA-seq (sci-RNA-seq)",
        "pseudobulk_k": 10,
        "target_library_depth_S": 1063.0,
        "is_prenormalized_or_bulk": 0,
        "qc_threshold": "Wilcoxon >= 3.7",
    },
    "l1000": {
        "dataset_label": "LINCS L1000",
        "modality": "Chemical",
        "assay_type": "Bulk landmark (L1000)",
        "pseudobulk_k": 1,
        "target_library_depth_S": float("nan"),
        "is_prenormalized_or_bulk": 1,
        "qc_threshold": "|LFC| >= 2.0",
    },
    "norman": {
        "dataset_label": "Norman CRISPRa",
        "modality": "Genetic",
        "assay_type": "Perturb-seq (CRISPRa)",
        "pseudobulk_k": 3,
        "target_library_depth_S": 12441.0,
        "is_prenormalized_or_bulk": 0,
        "qc_threshold": "Wilcoxon >= 4.2",
    },
    "hepg2": {
        "dataset_label": "Nadig/Replogle HepG2",
        "modality": "Genetic",
        "assay_type": "Perturb-seq (CRISPRi)",
        "pseudobulk_k": 3,
        "target_library_depth_S": 12142.0,
        "is_prenormalized_or_bulk": 0,
        "qc_threshold": "Wilcoxon >= 3.7",
    },
    "jurkat": {
        "dataset_label": "Nadig/Replogle Jurkat",
        "modality": "Genetic",
        "assay_type": "Perturb-seq (CRISPRi)",
        "pseudobulk_k": 3,
        "target_library_depth_S": 12142.0,
        "is_prenormalized_or_bulk": 0,
        "qc_threshold": "Wilcoxon >= 3.7",
    },
    "k562": {
        "dataset_label": "Nadig/Replogle K562",
        "modality": "Genetic",
        "assay_type": "Perturb-seq (CRISPRi)",
        "pseudobulk_k": 3,
        "target_library_depth_S": 12142.0,
        "is_prenormalized_or_bulk": 0,
        "qc_threshold": "Wilcoxon >= 3.7",
    },
    "rpe1": {
        "dataset_label": "Nadig/Replogle RPE1",
        "modality": "Genetic",
        "assay_type": "Perturb-seq (CRISPRi)",
        "pseudobulk_k": 3,
        "target_library_depth_S": 12142.0,
        "is_prenormalized_or_bulk": 0,
        "qc_threshold": "Wilcoxon >= 3.7",
    },
    "vcc": {
        "dataset_label": "Virtual Cell Challenge",
        "modality": "Genetic",
        "assay_type": "Perturb-seq (hESC)",
        "pseudobulk_k": 3,
        "target_library_depth_S": 52343.0,
        "is_prenormalized_or_bulk": 0,
        "qc_threshold": "Wilcoxon >= 3.7 (Unfiltered eval)",
    },
    "parse": {
        "dataset_label": "Parse 10M PBMC",
        "modality": "Cytokine",
        "assay_type": "scRNA-seq (Evercode)",
        "pseudobulk_k": 3,
        "target_library_depth_S": 52998.0,
        "is_prenormalized_or_bulk": 0,
        "qc_threshold": "Wilcoxon >= 3.7",
    },
    "dong": {
        "dataset_label": "Dong PBMC",
        "modality": "Cytokine",
        "assay_type": "scRNA-seq (10x)",
        "pseudobulk_k": 3,
        "target_library_depth_S": 2856.0,
        "is_prenormalized_or_bulk": 0,
        "qc_threshold": "Wilcoxon >= 3.0",
    },
    "tisch": {
        "dataset_label": "TISCH2 Clinical",
        "modality": "Clinical",
        "assay_type": "scRNA-seq (Pre-normalized)",
        "pseudobulk_k": 1,
        "target_library_depth_S": float("nan"),
        "is_prenormalized_or_bulk": 1,
        "qc_threshold": "Wilcoxon >= 4.2",
    },
}


def main() -> None:
    raw_tok = json.loads((HF_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: dict[str, int] = raw_tok["model"]["vocab"]

    gene_tokens: dict[str, int] = {}
    unused_padding_tokens: dict[str, int] = {}
    for tok_str, tok_id in vocab.items():
        if 262144 <= tok_id <= 282024:
            gene_tokens[tok_str] = tok_id
        elif tok_id >= 282025:
            unused_padding_tokens[tok_str] = tok_id

    assert len(gene_tokens) == 19881, f"Expected 19,881 gene tokens, got {len(gene_tokens)}"
    sorted_genes = sorted(gene_tokens.items(), key=lambda kv: kv[1])

    special_and_sign_tokens = {
        "pad": vocab["<pad>"],
        "eos": vocab["<eos>"],
        "bos": vocab["<bos>"],
        "sot": vocab["<|turn>"],
        "eot": vocab["<turn|>"],
        "plus_nospace": vocab["+"],
        "minus_nospace": vocab["-"],
        "plus_space": vocab["▁+"],
        "minus_space": vocab["▁-"],
        "newline": vocab.get("\n"),
        "space": vocab.get("▁"),
    }
    print("Special & sign token IDs:", special_and_sign_tokens)
    print(f"Verified exact 19,881 extended HGNC gene tokens: [{sorted_genes[0]} .. {sorted_genes[-1]}]")
    print(f"Unused vocabulary padding tokens (>=282025): {len(unused_padding_tokens)}")

    kg = json.loads((HF_DIR / "kg_sentences.json").read_text(encoding="utf-8"))
    kg_genes = {g.upper() for g in kg.keys()}
    gene_token_set = set(gene_tokens.keys())
    print(f"Overlap(19,881 gene tokens, kg_sentences): {len(gene_token_set & kg_genes)} / {len(gene_token_set)}")

    # Also check how many HGNC genes happen to already be single tokens in base Gemma 4 vocab (<262144)!
    all_decoder_genes: set[str] = set()
    for name in TABLE_M4:
        md = json.loads((HF_DIR / "decoders" / name / "mean_delta_global.json").read_text(encoding="utf-8"))
        all_decoder_genes.update(g.upper() for g in md.keys())

    base_gene_tokens: dict[str, int] = {}
    missing_genes: list[str] = []
    for g in sorted(all_decoder_genes | kg_genes):
        if g in gene_tokens:
            continue
        if g in vocab:
            base_gene_tokens[g] = vocab[g]
        elif f"▁{g}" in vocab:
            base_gene_tokens[g] = vocab[f"▁{g}"]
        else:
            missing_genes.append(g)
    print(f"Total unique genes across decoders+KG: {len(all_decoder_genes | kg_genes)}")
    print(f"  In extended [262144..282024]: {len((all_decoder_genes | kg_genes) & gene_token_set)}")
    print(f"  Already single-token in base vocab (<262144): {len(base_gene_tokens)} (sample: {list(base_gene_tokens.items())[:10]})")
    print(f"  Multi-subword fallback genes: {len(missing_genes)} (sample: {missing_genes[:10]})")

    ctrls = json.loads((HF_DIR / "controls_sample.json").read_text(encoding="utf-8"))
    ctrl_stats = {}
    for ds, obj in ctrls.items():
        exprs = np.array([c["expression"] for c in obj["cells"]], dtype=np.float32)
        ctrl_stats[ds] = {
            "n_control_cells": len(obj["cells"]),
            "zero_fraction": float((exprs == 0).mean()),
            "mean_all": float(exprs.mean()),
            "std_all": float(exprs.std()),
            "mean_nonzero": float(exprs[exprs > 0].mean()),
            "implied_depth_expm1": float(np.expm1(exprs).sum(axis=1).mean()),
        }
        print(f"Control sample empirical stats [{ds}]: {ctrl_stats[ds]}")

    rows = []
    print("\n13 Assay Decoders Metadata & Sufficient Statistics:")
    header_fmt = "{:<11s} {:<9s} {:>6s} {:>6s} {:>4s} {:>8s} {:>7s} {:>7s} {:>8s} {:>8s} {:>8s}"
    print(header_fmt.format("decoder", "modality", "ngenes", "1tok%", "k", "S", "N_up", "N_dn", "xbase_m", "xbase_sd", "|md|_m"))
    for name in sorted(TABLE_M4.keys()):
        dec_dir = HF_DIR / "decoders" / name
        md = json.loads((dec_dir / "mean_delta_global.json").read_text(encoding="utf-8"))
        md_genes = {g.upper() for g in md.keys()}
        in_ext = len(md_genes & gene_token_set)
        in_base = len(md_genes & set(base_gene_tokens.keys()))

        md_vals = np.array(list(md.values()), dtype=np.float32)
        with safe_open(str(dec_dir / "model.safetensors"), framework="numpy") as f:
            bn_mean = f.get_tensor("bn0.running_mean")
            bn_var = f.get_tensor("bn0.running_var")
            out_w = f.get_tensor("mlp.7.weight")
            out_b = f.get_tensor("mlp.7.bias")

        meta = TABLE_M4[name]
        S_val = meta["target_library_depth_S"]
        pct_1tok = 100.0 * (in_ext + in_base) / len(md)
        row = {
            "decoder": name,
            "dataset_label": meta["dataset_label"],
            "modality": meta["modality"],
            "assay_type": meta["assay_type"],
            "n_genes": len(md),
            "genes_in_ext_vocab": in_ext,
            "genes_in_base_vocab": in_base,
            "genes_single_token_pct": round(pct_1tok, 3),
            "pseudobulk_k": meta["pseudobulk_k"],
            "target_library_depth_S": None if np.isnan(S_val) else S_val,
            "log10_S": None if np.isnan(S_val) else round(float(np.log10(S_val)), 5),
            "is_prenormalized_or_bulk": meta["is_prenormalized_or_bulk"],
            "bn_is_up_mean": round(float(bn_mean[0]), 5),
            "bn_rank_mean": round(float(bn_mean[1]), 3),
            "bn_rank_std": round(float(np.sqrt(bn_var[1])), 3),
            "bn_N_up_mean": round(float(bn_mean[2]), 3),
            "bn_N_down_mean": round(float(bn_mean[3]), 3),
            "bn_xbase_mean": round(float(bn_mean[12]), 5),
            "bn_xbase_std": round(float(np.sqrt(bn_var[12])), 5),
            "task_oh_means": json.dumps([round(float(x), 4) for x in bn_mean[4:12]]),
            "mean_delta_abs_mean": round(float(np.abs(md_vals).mean()), 6),
            "mean_delta_std": round(float(md_vals.std()), 6),
            "mean_delta_nonzero_frac": round(float((np.abs(md_vals) > 1e-6).mean()), 5),
            "out_bias": round(float(out_b[0]), 6),
            "out_weight_norm": round(float(np.linalg.norm(out_w)), 6),
        }
        rows.append(row)
        s_disp = "bulk/pre" if np.isnan(S_val) else f"{S_val:,.0f}"
        print(header_fmt.format(
            name, meta["modality"], str(len(md)), f"{pct_1tok:.1f}%",
            str(meta["pseudobulk_k"]), s_disp,
            f"{bn_mean[2]:.1f}", f"{bn_mean[3]:.1f}",
            f"{bn_mean[12]:.3f}", f"{np.sqrt(bn_var[12]):.3f}",
            f"{np.abs(md_vals).mean():.4f}"
        ))

    print("\nTask one-hot training mixtures across decoders (bn0.running_mean[4:12]):")
    for r in rows:
        print(f"  {r['decoder']:12s}: {r['task_oh_means']}")

    with open(RESULTS_DIR / "assay_decoder_metadata.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    (RESULTS_DIR / "assay_decoder_metadata.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    # Unified 1-token lookup combining extended [262144..282024] + base vocab 1-token genes
    unified_gene_to_id = {**base_gene_tokens, **dict(sorted_genes)}
    registry = {
        "vocab_size_total": len(vocab),
        "base_vocab_size": 262144,
        "num_extended_gene_tokens": len(gene_tokens),
        "num_base_vocab_single_token_genes": len(base_gene_tokens),
        "num_total_single_token_genes": len(unified_gene_to_id),
        "extended_gene_id_range": [262144, 282024],
        "unused_padding_id_range": [282025, 282239],
        "special_and_sign_tokens": special_and_sign_tokens,
        "control_sample_empirical_stats": ctrl_stats,
        "extended_gene_to_token_id": dict(sorted_genes),
        "base_vocab_gene_to_token_id": base_gene_tokens,
        "unified_gene_to_token_id": unified_gene_to_id,
    }
    (RESULTS_DIR / "gene_token_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"\nSaved {RESULTS_DIR / 'gene_token_registry.json'} and {RESULTS_DIR / 'assay_decoder_metadata.csv'}.")


if __name__ == "__main__":
    main()
