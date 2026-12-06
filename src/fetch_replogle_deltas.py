"""Download Replogle perturbation_deltas.parquet and check cellgemma-e4b blob download bytes."""

from __future__ import annotations

import os

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import time
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def main() -> None:
    blobs = Path.home() / ".cache" / "huggingface" / "hub" / "models--google--cellgemma-e4b" / "blobs"
    if blobs.exists():
        tot_gb = sum(f.stat().st_size for f in blobs.iterdir() if f.is_file()) / (1024**3)
        print(f"cellgemma-e4b blobs total so far: {tot_gb:.2f} GiB / 14.42 GiB")
        for f in sorted(blobs.iterdir(), key=lambda x: x.stat().st_size, reverse=True)[:5]:
            print(f"  {f.name[:32]}... : {f.stat().st_size/(1024**3):.3f} GiB")

    t0 = time.time()
    for rf in ["k562ess/perturbation_deltas.parquet", "rpe1/perturbation_deltas.parquet"]:
        p = hf_hub_download(
            repo_id="nicolas-lynn/replogle-perturb",
            filename=rf,
            repo_type="dataset",
            local_dir=str(DATA_DIR / "replogle"),
        )
        print(f"Downloaded {rf}: {Path(p).stat().st_size/1e6:.1f} MB ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
