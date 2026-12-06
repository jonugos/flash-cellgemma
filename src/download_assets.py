"""Download google/cellgemma-e4b weights and compact real Tahoe-100M + Norman Perturb-seq slices."""

from __future__ import annotations

import time
import urllib.request
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    print("[1/3] Downloading Tahoe-100M metadata, pseudobulk DE shard, and single-cell shard...", flush=True)
    tahoe_files = [
        "metadata/cell_line_metadata.parquet",
        "metadata/drug_metadata.parquet",
        "metadata/gene_metadata.parquet",
        "metadata/sample_metadata.parquet",
        "metadata/gene_vocabulary.json",
        "metadata/pseudobulk_differential_expression/train-00000-of-01026.parquet",
        "metadata/pseudobulk_differential_expression/train-00001-of-01026.parquet",
        "data/train-00000-of-03388.parquet",
    ]
    for rf in tahoe_files:
        p = hf_hub_download(
            repo_id="tahoebio/Tahoe-100M",
            filename=rf,
            repo_type="dataset",
            local_dir=str(DATA_DIR / "tahoe_slice"),
        )
        print(f"  Cached Tahoe file: {rf} ({Path(p).stat().st_size / 1e6:.2f} MB)", flush=True)

    print("[2/3] Downloading Replogle/Nadig zero-shot split manifests & GEARS Norman CRISPRa K562...", flush=True)
    for toml_f in ["k562_zeroshot.toml", "hepg2_zeroshot.toml", "jurkat_zeroshot.toml", "rpe1_zeroshot.toml"]:
        hf_hub_download(
            repo_id="arcinstitute/State-Replogle-Filtered",
            filename=toml_f,
            repo_type="dataset",
            local_dir=str(DATA_DIR / "replogle_splits"),
        )
    norman_zip = DATA_DIR / "norman.zip"
    norman_h5ad = DATA_DIR / "norman" / "perturb_processed.h5ad"
    if not norman_h5ad.exists():
        try:
            url = "https://dataverse.harvard.edu/api/access/datafile/6154020"
            print(f"  Fetching Norman 2019 Perturb-seq from {url}...", flush=True)
            urllib.request.urlretrieve(url, str(norman_zip))
            with zipfile.ZipFile(norman_zip, "r") as zf:
                zf.extractall(str(DATA_DIR))
            print(f"  Extracted Norman h5ad ({norman_h5ad.exists()})", flush=True)
        except Exception as e:
            print(f"  Norman download note: {e}", flush=True)

    print("[3/3] Pre-caching google/cellgemma-e4b into Hugging Face Hub cache...", flush=True)
    model_path = snapshot_download(
        repo_id="google/cellgemma-e4b",
        allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
    )
    print(f"Done in {time.time() - t0:.1f}s! Model cached at: {model_path}", flush=True)


if __name__ == "__main__":
    main()
