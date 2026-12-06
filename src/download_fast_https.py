"""Fast pure-HTTPS download (HF_HUB_DISABLE_XET=1) of benchmark slices + google/cellgemma-e4b."""

from __future__ import annotations

import os

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.time()
    print("[1/3] Downloading Replogle K562 & RPE1 pseudobulks + DE padj...", flush=True)
    for rf in [
        "k562ess/pseudobulks.h5ad",
        "k562ess/de_padj.parquet",
        "rpe1/pseudobulks.h5ad",
        "rpe1/de_padj.parquet",
    ]:
        p = hf_hub_download(
            repo_id="nicolas-lynn/replogle-perturb",
            filename=rf,
            repo_type="dataset",
            local_dir=str(DATA_DIR / "replogle"),
        )
        print(f"  Cached {rf}: {Path(p).stat().st_size / 1e6:.2f} MB ({time.time()-t0:.1f}s)", flush=True)

    print("[2/3] Downloading Tahoe-100M complete cell-line h5ad slices (NCI-H596, NCI-H2122)...", flush=True)
    for rf in [
        "Tahoe-100M/data/cell_lines/NCI-H596.h5ad",
        "Tahoe-100M/data/cell_lines/NCI-H2122.h5ad",
    ]:
        p = hf_hub_download(
            repo_id="AlphaSlayer/sc-perturb-collection",
            filename=rf,
            repo_type="dataset",
            local_dir=str(DATA_DIR / "sc_perturb"),
        )
        print(f"  Cached {rf}: {Path(p).stat().st_size / 1e6:.2f} MB ({time.time()-t0:.1f}s)", flush=True)

    print("[3/3] Downloading google/cellgemma-e4b shards over HTTPS (HF_HUB_DISABLE_XET=1)...", flush=True)
    # Remove any 0-byte .incomplete files left by xet
    blobs = Path.home() / ".cache" / "huggingface" / "hub" / "models--google--cellgemma-e4b" / "blobs"
    if blobs.exists():
        for inc in blobs.glob("*.incomplete"):
            if inc.stat().st_size == 0:
                try:
                    inc.unlink()
                except OSError:
                    pass

    model_dir = snapshot_download(
        repo_id="google/cellgemma-e4b",
        allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
        max_workers=4,
    )
    print(f"ALL DOWNLOADS COMPLETE in {time.time() - t0:.1f}s -> {model_dir}", flush=True)


if __name__ == "__main__":
    main()
