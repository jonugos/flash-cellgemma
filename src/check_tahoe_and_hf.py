"""Check xet download speed, find DMSO control shards in Tahoe, and list HF Hub CRISPR datasets."""

from __future__ import annotations

import os
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
TS = ROOT / "data" / "tahoe_slice"


def main() -> None:
    local_hf = Path(os.environ.get("LOCALAPPDATA", "")) / "huggingface"
    if local_hf.exists():
        files = [f for f in local_hf.rglob("*") if f.is_file()]
        print(f"LOCALAPPDATA/huggingface: {sum(f.stat().st_size for f in files)/(1024**3):.2f} GiB across {len(files)} files")

    hub_blobs = Path.home() / ".cache" / "huggingface" / "hub" / "models--google--cellgemma-e4b" / "blobs"
    if hub_blobs.exists():
        for f in sorted(hub_blobs.iterdir(), key=lambda x: x.stat().st_size, reverse=True)[:8]:
            print(f"  blob {f.name}: {f.stat().st_size/(1024**3):.3f} GiB")

    # Inspect sample_metadata.parquet for DMSO controls!
    sm = pq.read_table(TS / "metadata/sample_metadata.parquet")
    drugs = sm.column("drug").to_pylist()
    samples = sm.column("sample").to_pylist()
    plates = sm.column("plate").to_pylist()
    dmso_rows = [(s, p, d) for s, p, d in zip(samples, plates, drugs) if "dmso" in str(d).lower() or "ctrl" in str(d).lower() or "control" in str(d).lower()]
    print(f"\nTahoe DMSO/control samples in sample_metadata ({len(dmso_rows)}): {dmso_rows[:12]}")

    # Check DE shard 0 drugs & statistics!
    de0 = pq.read_table(TS / "metadata/pseudobulk_differential_expression/train-00000-of-01026.parquet")
    # Group summary for first 10 conditions in DE shard 0
    import numpy as np
    n_rows = de0.num_rows
    drugs_de = de0.column("drug").to_pylist()
    cells_de = de0.column("Cell_ID_Cellosaur").to_pylist()
    concs_de = de0.column("concentration").to_pylist()
    padj_de = de0.column("padj").to_numpy(zero_copy_only=False)
    lfc_de = de0.column("log2FoldChange").to_numpy(zero_copy_only=False)
    stat_de = de0.column("stat").to_numpy(zero_copy_only=False)

    # Notice each condition block in DE shard 0 is 62,710 genes!
    block = 62710
    print(f"\nDE shard 0 condition blocks (total rows={n_rows}, n_blocks={n_rows // block}):")
    for b in range(min(12, n_rows // block)):
        sl = slice(b * block, (b + 1) * block)
        p_sub = padj_de[sl]
        st_sub = stat_de[sl]
        n_sig = int(np.sum(np.nan_to_num(p_sub, nan=1.0) < 0.05))
        max_stat = float(np.nanmax(np.abs(st_sub)))
        print(f"  block {b:2d}: drug={drugs_de[b*block]:20s} cell={cells_de[b*block]} conc={concs_de[b*block]:.3g} n_sig(FDR<.05)={n_sig:5d} max|stat|={max_stat:.2f}")

    # Search HuggingFace Hub for compact Perturb-seq / single-cell CRISPR h5ad/parquet datasets
    api = HfApi()
    for query in ["scperturb", "perturb-seq", "Norman2019", "Replogle", "Adamson", "Perturb"]:
        res = list(api.list_datasets(search=query, limit=8))
        for r in res:
            try:
                info = api.dataset_info(r.id, files_metadata=True)
                small_files = [(s.rfilename, round((s.size or 0)/1e6, 1)) for s in info.siblings if 0.5e6 < (s.size or 0) < 600e6]
                if small_files:
                    print(f"HF dataset {r.id}: {small_files[:5]}")
            except Exception:
                pass


if __name__ == "__main__":
    main()
