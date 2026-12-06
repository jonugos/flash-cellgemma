"""Check model download progress in HF cache and inspect Tahoe + scPerturb K562 datasets."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def main() -> None:
    hf_cache = Path.home() / ".cache" / "huggingface"
    for sub in ["hub/models--google--cellgemma-e4b", "xet"]:
        p = hf_cache / sub
        if p.exists():
            files = [f for f in p.rglob("*") if f.is_file()]
            tot_gb = sum(f.stat().st_size for f in files) / (1024**3)
            big = [(f.name, round(f.stat().st_size / (1024**3), 2)) for f in files if f.stat().st_size > 50e6]
            print(f"Cache {sub}: {tot_gb:.2f} GiB across {len(files)} files; big={big}")

    # Inspect Tahoe single-cell shard 0 vs pseudobulk DE shard 0
    ts = DATA_DIR / "tahoe_slice"
    sc = pq.read_table(ts / "data/train-00000-of-03388.parquet", columns=["drug", "sample", "cell_line_id", "plate", "canonical_smiles", "moa-fine"])
    drugs_sc = set(sc.column("drug").to_pylist())
    cells_sc = set(sc.column("cell_line_id").to_pylist())
    plates_sc = set(sc.column("plate").to_pylist())
    print(f"\nTahoe SC shard 0: rows={sc.num_rows}, unique drugs={len(drugs_sc)}, cell_lines={len(cells_sc)}, plates={plates_sc}")
    # Count DMSO controls in SC shard 0
    drug_list = sc.column("drug").to_pylist()
    cl_list = sc.column("cell_line_id").to_pylist()
    from collections import Counter
    top_drugs = Counter(drug_list).most_common(12)
    print("  Top drugs in SC shard 0:", top_drugs)

    de0 = pq.read_table(
        ts / "metadata/pseudobulk_differential_expression/train-00000-of-01026.parquet",
        columns=["drug", "Cell_ID_Cellosaur", "concentration", "concentration_unit", "plate", "n_cells_trt", "n_cells_ctrl"],
    )
    de_pairs = Counter(zip(
        de0.column("drug").to_pylist(),
        de0.column("Cell_ID_Cellosaur").to_pylist(),
        de0.column("concentration").to_pylist(),
        de0.column("plate").to_pylist(),
    ))
    print(f"Tahoe DE shard 0: rows={de0.num_rows}, unique (drug, cell, conc, plate) conditions={len(de_pairs)}")
    print("  Sample DE conditions:", list(de_pairs.items())[:8])

    # Check scPerturb Zenodo record 10044268 (or 7041849) for compact K562 CRISPR Perturb-seq
    for rec_id in ["10044268", "7041849"]:
        try:
            url = f"https://zenodo.org/api/records/{rec_id}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                zdata = json.loads(resp.read().decode("utf-8"))
            print(f"\nZenodo {rec_id} CRISPR K562 files:")
            for f in zdata.get("files", []):
                k = f["key"]
                if any(w in k.lower() for w in ["norman", "adamson", "dixit", "replogle", "papalexi"]):
                    print(f"  {k:55s} {f['size']/1e6:8.1f} MB  {f['links']['self']}")
            break
        except Exception as e:
            print(f"Zenodo {rec_id} err:", e)


if __name__ == "__main__":
    main()
