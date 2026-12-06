"""Parallel HTTP Range downloader for a single specified safetensors shard."""

from __future__ import annotations

import concurrent.futures
import sys
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter

ROOT = Path(__file__).resolve().parents[1]
DEST_DIR = ROOT / "shared" / "data_cache" / "cellgemma_weights"
DEST_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 4 * 1024 * 1024
NUM_WORKERS = 64


def main() -> None:
    shard_name = sys.argv[1]
    final_path = DEST_DIR / shard_name
    url = f"https://huggingface.co/google/cellgemma-e4b/resolve/main/{shard_name}"

    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=NUM_WORKERS + 16, pool_maxsize=NUM_WORKERS + 16)
    session.mount("https://", adapter)

    r0 = session.get(url, headers={"Range": "bytes=0-0"}, timeout=30)
    r0.raise_for_status()
    cdn_url = r0.url
    total_size = int(r0.headers["Content-Range"].split("/")[-1])
    r0.close()

    if final_path.exists() and final_path.stat().st_size == total_size:
        print(f"[SKIP] {shard_name} already exists.", flush=True)
        return

    part_path = DEST_DIR / f"{shard_name}.parpart"
    with open(part_path, "wb") as fp:
        fp.truncate(total_size)

    ranges = [(s, min(s + CHUNK_SIZE - 1, total_size - 1)) for s in range(0, total_size, CHUNK_SIZE)]
    t0 = time.time()
    completed = 0

    def fetch_chunk(bounds: tuple[int, int]) -> tuple[int, bytes]:
        s, e = bounds
        for attempt in range(6):
            try:
                resp = session.get(cdn_url, headers={"Range": f"bytes={s}-{e}"}, timeout=45)
                if resp.status_code in (200, 206) and len(resp.content) == (e - s + 1):
                    return s, resp.content
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        r_ref = session.get(url, headers={"Range": f"bytes={s}-{e}"}, timeout=45)
        r_ref.raise_for_status()
        return s, r_ref.content

    with open(part_path, "r+b") as fp:
        with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_WORKERS) as pool:
            futs = [pool.submit(fetch_chunk, b) for b in ranges]
            for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                off, data = fut.result()
                fp.seek(off)
                fp.write(data)
                completed += len(data)
                if idx % 200 == 0 or idx == len(ranges):
                    dt = max(time.time() - t0, 1e-3)
                    print(
                        f"[{shard_name}] {completed/1e9:.2f}/{total_size/1e9:.2f} GB "
                        f"({100.0*completed/total_size:.1f}%) at {completed/1e6/dt:.1f} MB/s",
                        flush=True,
                    )

    part_path.replace(final_path)
    print(f"[DONE] {shard_name} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
