"""Inspect pre-staged CellGemma tokenizer, control profiles, decoders, KG sentences, and HF cache."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
HF_DIR = ROOT / "shared" / "hf_assets"
PAPER_DIR = ROOT


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    raw_tok = json.loads((HF_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: dict[str, int] = raw_tok["model"]["vocab"]
    added: list[dict] = raw_tok.get("added_tokens", [])
    print(f"raw vocab len: {len(vocab)}, added_tokens len: {len(added)}")

    # Check exact sign tokens and gene tokens
    probe_syms = [
        "+", "-", "▁+", "▁-", " +", " -", "\n+", "\n-",
        "TP53", "▁TP53", "MYC", "▁MYC", "CD274", "▁CD274", "GPNMB", "▁GPNMB",
        "RPS6", "▁RPS6", "SLC7A11", "▁SLC7A11",
    ]
    print("\nVocab symbol lookups:")
    for sym in probe_syms:
        in_vocab = vocab.get(sym)
        in_added = [a["id"] for a in added if a["content"] == sym]
        if in_vocab is not None or in_added:
            print(f"  {sym!r:14s}: vocab_id={in_vocab}, added_id={in_added}")

    ext_vocab = sorted([(k, v) for k, v in vocab.items() if v >= 262144], key=lambda x: x[1])
    ext_added = sorted([a for a in added if a["id"] >= 262144], key=lambda x: x["id"])
    print(f"\next_vocab (>=262144): {len(ext_vocab)}, ext_added (>=262144): {len(ext_added)}")
    if ext_vocab:
        print("  first 15 ext_vocab:", ext_vocab[:15])
        print("  last 15 ext_vocab:", ext_vocab[-15:])
    if ext_added:
        print("  first 15 ext_added:", [(a["id"], a["content"], a.get("lstrip"), a.get("rstrip")) for a in ext_added[:15]])
        print("  last 15 ext_added:", [(a["id"], a["content"], a.get("lstrip"), a.get("rstrip")) for a in ext_added[-15:]])

    # Inspect tokenizers library directly if installed
    try:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(HF_DIR / "tokenizer.json"))
        for test_s in [
            "<bos><|turn>user\nTarget: <turn|>\n<|turn>model\n",
            "<bos><|turn>user\nTarget: <turn|>\n<|turn>model\n+RPS6 -SLC7A11 +CD274 -MYC",
            "+RPS6 -SLC7A11 +CD274 -MYC",
            "Source: MT-ND4 RPS6 CD274 MYC",
        ]:
            enc = tk.encode(test_s, add_special_tokens=False)
            print(f"\nEncode {test_s!r}:")
            print("  ids :", enc.ids)
            print("  toks:", enc.tokens)
    except Exception as e:
        print("tokenizers library not yet installed:", e)

    # 2. Inspect controls_sample.json
    ctrls = json.loads((HF_DIR / "controls_sample.json").read_text(encoding="utf-8"))
    print(f"\ncontrols_sample.json datasets ({len(ctrls)}): {list(ctrls.keys())}")
    for ds, obj in ctrls.items():
        genes = obj["genes"]
        cells = obj["cells"]
        exprs = np.array([c["expression"] for c in cells], dtype=np.float32)
        sparsity = float((exprs == 0).mean())
        mean_pos = float(exprs[exprs > 0].mean()) if (exprs > 0).any() else 0.0
        max_val = float(exprs.max())
        sum_expm1 = float(np.expm1(np.clip(exprs, -10, 15)).sum(axis=1).mean())
        meta_keys = [k for k in cells[0].keys() if k != "expression"]
        sample_meta = {k: cells[0][k] for k in meta_keys}
        print(
            f"  {ds:12s}: n_genes={len(genes):5d}, n_cells={len(cells):3d}, "
            f"zero_frac={sparsity:.3f}, mean_nz={mean_pos:.3f}, max={max_val:.2f}, "
            f"mean_sum_expm1={sum_expm1:10.1f}, meta={sample_meta}"
        )

    # 3. Inspect all 13 decoders
    print("\nDecoders:")
    for dec_dir in sorted((HF_DIR / "decoders").iterdir()):
        cfg = json.loads((dec_dir / "config.json").read_text(encoding="utf-8"))
        md = json.loads((dec_dir / "mean_delta_global.json").read_text(encoding="utf-8"))
        with safe_open(str(dec_dir / "model.safetensors"), framework="numpy") as f:
            keys = list(f.keys())
            shapes = {k: f.get_tensor(k).shape for k in keys}
            n_params = sum(int(np.prod(s)) for s in shapes.values())
        md_vals = np.array(list(md.values()), dtype=np.float32)
        print(
            f"  {dec_dir.name:12s}: cfg={cfg}, params={n_params}, "
            f"n_md={len(md):5d}, md_abs_mean={np.abs(md_vals).mean():.4f}, "
            f"md_min={md_vals.min():.3f}, md_max={md_vals.max():.3f}"
        )
    print("  Sample decoder tensor shapes:", shapes)

    # 4. Inspect kg_sentences.json
    kg = json.loads((HF_DIR / "kg_sentences.json").read_text(encoding="utf-8"))
    print(f"\nkg_sentences.json: {len(kg)} genes. Sample MYC:\n  {kg.get('MYC', '')[:240]}...")

    # 5. Check HuggingFace cache
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    print(f"\nChecking HF hub cache at {hf_cache}:")
    if hf_cache.exists():
        for d in sorted(hf_cache.iterdir()):
            if d.is_dir():
                sz = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / (1024**3)
                print(f"  {d.name}: {sz:.2f} GiB")
    else:
        print("  HF cache dir does not exist yet.")


if __name__ == "__main__":
    main()
