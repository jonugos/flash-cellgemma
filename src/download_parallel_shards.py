"""High-speed parallel HTTP Range downloader for google/cellgemma-e4b safetensors shards."""

from __future__ import annotations

import concurrent.futures
import shutil
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[1]
HF_ASSETS = ROOT / "shared" / "hf_assets"
DEST_DIR = ROOT / "shared" / "data_cache" / "cellgemma_weights"
DEST_DIR.mkdir(parents=True, exist_ok=True)

SHARDS = [
    "model-00001-of-00003.safetensors",
    "model-00002-of-00003.safetensors",
    "model-00003-of-00003.safetensors",
]
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB range chunks
NUM_WORKERS = 96


def download_shard(shard_name: str, session: requests.Session) -> None:
    final_path = DEST_DIR / shard_name
    url = f"https://huggingface.co/google/cellgemma-e4b/resolve/main/{shard_name}"
    r0 = session.get(url, headers={"Range": "bytes=0-0"}, timeout=30)
    r0.raise_for_status()
    cdn_url = r0.url
    total_size = int(r0.headers["Content-Range"].split("/")[-1])
    r0.close()

    if final_path.exists() and final_path.stat().st_size == total_size:
        print(f"[SKIP] {shard_name} already complete ({total_size/1e9:.3f} GB)", flush=True)
        return

    part_path = DEST_DIR / f"{shard_name}.part"
    with open(part_path, "wb") as fp:
        fp.truncate(total_size)

    ranges = [(s, min(s + CHUNK_SIZE - 1, total_size - 1)) for s in range(0, total_size, CHUNK_SIZE)]
    t0 = time.time()
    completed_bytes = 0

    def fetch_chunk(bounds: tuple[int, int]) -> tuple[int, bytes]:
        s, e = bounds
        for attempt in range(5):
            try:
                resp = session.get(cdn_url, headers={"Range": f"bytes={s}-{e}"}, timeout=45)
                if resp.status_code in (200, 206):
                    data = resp.content
                    if len(data) == (e - s + 1):
                        return s, data
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        # Refresh signed CDN URL if expired
        r_ref = session.get(url, headers={"Range": f"bytes={s}-{e}"}, timeout=45)
        r_ref.raise_for_status()
        return s, r_ref.content

    with open(part_path, "r+b") as fp:
        with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            futures = [pool.submit(fetch_chunk, b) for b in ranges]
            for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                offset, payload = fut.result()
                fp.seek(offset)
                fp.write(payload)
                completed_bytes += len(payload)
                if idx % 150 == 0 or idx == len(ranges):
                    dt = max(time.time() - t0, 1e-3)
                    print(
                        f"  [{shard_name}] {completed_bytes/1e9:.2f}/{total_size/1e9:.2f} GB "
                        f"({100.0*completed_bytes/total_size:.1f}%) at {completed_bytes/1e6/dt:.1f} MB/s",
                        flush=True,
                    )

    part_path.replace(final_path)
    print(f"[OK] Finished {shard_name} in {time.time()-t0:.1f}s!", flush=True)


def main() -> None:
    # Copy config & tokenizer JSONs from shared/hf_assets so DEST_DIR is a complete self-contained HF checkpoint
    for fname in [
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]:
        src = HF_ASSETS / fname
        dst = DEST_DIR / fname
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=NUM_WORKERS + 16, pool_maxsize=NUM_WORKERS + 16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    t_all = time.time()
    for sh in SHARDS:
        download_shard(sh, session)
    print(f"\nALL 3 SHARDS DOWNLOADED ({time.time()-t_all:.1f}s) -> {DEST_DIR}", flush=True)


if __name__ == "__main__":
    main()
