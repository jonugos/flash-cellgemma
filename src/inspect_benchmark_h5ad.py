"""Inspect HDF5/parquet structure of downloaded Replogle K562/RPE1 and Tahoe NCI-H596/H2122 slices using h5py + pyarrow."""

from __future__ import annotations

from pathlib import Path

import h5py
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def inspect_h5ad(path: Path) -> None:
    print(f"\n=== H5AD: {path.name} ({path.stat().st_size/1e6:.2f} MB) ===")
    with h5py.File(path, "r") as f:
        print("  top keys:", list(f.keys()))
        if "X" in f:
            x = f["X"]
            if isinstance(x, h5py.Dataset):
                print("  X dataset shape/dtype:", x.shape, x.dtype)
            else:
                print("  X sparse group keys/attrs:", list(x.keys()), dict(x.attrs))
        for grp_name in ["obs", "var"]:
            if grp_name in f:
                g = f[grp_name]
                print(f"  {grp_name} keys:", list(g.keys())[:20], "attrs:", dict(g.attrs))


def main() -> None:
    inspect_h5ad(DATA_DIR / "replogle" / "k562ess" / "pseudobulks.h5ad")
    inspect_h5ad(DATA_DIR / "replogle" / "rpe1" / "pseudobulks.h5ad")
    inspect_h5ad(DATA_DIR / "sc_perturb" / "Tahoe-100M" / "data" / "cell_lines" / "NCI-H596.h5ad")
    inspect_h5ad(DATA_DIR / "sc_perturb" / "Tahoe-100M" / "data" / "cell_lines" / "NCI-H2122.h5ad")

    for pq_rel in ["k562ess/de_padj.parquet", "rpe1/de_padj.parquet"]:
        p = DATA_DIR / "replogle" / pq_rel
        pf = pq.ParquetFile(p)
        print(f"\n=== Parquet: {pq_rel} (rows={pf.metadata.num_rows}, cols={pf.metadata.num_columns}) ===")
        print("  first 12 cols:", pf.schema.names[:12], "last 5 cols:", pf.schema.names[-5:])

    # Also read zero-shot split manifests from State-Replogle-Filtered
    for tf in ["k562_zeroshot.toml", "rpe1_zeroshot.toml"]:
        tp = DATA_DIR / "replogle_splits" / tf
        print(f"\n=== {tf} ===")
        print(tp.read_text(encoding="utf-8")[:600])


if __name__ == "__main__":
    main()
