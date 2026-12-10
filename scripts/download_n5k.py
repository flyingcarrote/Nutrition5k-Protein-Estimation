"""Download ONLY the Nutrition5k files this project needs (proposal §3.2–3.3, decision D1).

The full bucket is ~181 GB, almost all of it side-angle video. We need:
  metadata/ (3 CSVs) + dish_ids/splits/depth_{train,test}_ids.txt     -> a few MB
  imagery/realsense_overhead/<dish_id>/rgb.png + depth_raw.png         -> only for dishes in the depth splits
We skip depth_color.png (visualisation only) and everything under side_angles/.

No gsutil or Google account needed: the bucket is public over HTTPS. Standard library only.
Resumable: re-running skips files that are already complete.

Usage (from the project folder):
  python scripts/download_n5k.py                     # everything we need -> n5k/
  python scripts/download_n5k.py --limit 200         # quick start: metadata + 200 dishes to test the pipeline
  python scripts/download_n5k.py --modalities rgb    # RGB only (if the team drops sensor depth)
  python scripts/download_n5k.py --dry-run           # just count files and estimate size
"""
from __future__ import annotations

import argparse
import random
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://storage.googleapis.com/nutrition5k_dataset/nutrition5k_dataset"
META_FILES = ["metadata/dish_metadata_cafe1.csv", "metadata/dish_metadata_cafe2.csv",
              "metadata/ingredients_metadata.csv",
              "dish_ids/splits/depth_train_ids.txt", "dish_ids/splits/depth_test_ids.txt"]
IMG_FILES = {"rgb": "rgb.png", "depth": "depth_raw.png", "depth_color": "depth_color.png"}


def fetch(url: str, dst: Path, retries: int = 4, timeout: int = 60) -> tuple[str, int]:
    """Download url -> dst atomically. Returns (status, bytes). status: ok | skip | missing | error:<msg>."""
    if dst.exists() and dst.stat().st_size > 0:
        return "skip", dst.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
                n = 0
                while chunk := r.read(1 << 16):
                    f.write(chunk); n += len(chunk)
            tmp.replace(dst)
            return "ok", n
        except urllib.error.HTTPError as e:
            if e.code == 404:
                tmp.unlink(missing_ok=True)
                try:
                    dst.parent.rmdir()   # don't leave empty dish folders (EDA counts folders on disk)
                except OSError:
                    pass
                return "missing", 0
            err = f"HTTP {e.code}"
        except Exception as e:  # network hiccup -> retry with backoff
            err = type(e).__name__
        time.sleep(2 ** attempt)
    tmp.unlink(missing_ok=True)
    return f"error:{err}", 0


def head_size(url: str) -> int:
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(r.headers.get("Content-Length", 0))
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="n5k", help="target folder (default: n5k)")
    ap.add_argument("--modalities", nargs="+", default=["rgb", "depth"], choices=list(IMG_FILES))
    ap.add_argument("--splits", nargs="+", default=["train", "test"], choices=["train", "test"])
    ap.add_argument("--limit", type=int, default=0, help="download only N dishes (random, same seed every time)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dry-run", action="store_true", help="count files and estimate total size, download nothing")
    ap.add_argument("--base-url", default=BASE, help=argparse.SUPPRESS)
    a = ap.parse_args()
    out = Path(a.out)

    # 1) metadata + split files (small, always)
    print(f"[1/2] metadata and split files -> {out}/")
    for rel in META_FILES:
        st, n = fetch(f"{a.base_url}/{rel}", out / rel)
        print(f"  {st:8s} {n/1e6:7.2f} MB  {rel}")
        if st.startswith("error") or (st == "missing" and "depth_" in rel):
            sys.exit(f"could not get {rel} ({st}); check your internet connection / proxy and re-run")

    # 2) overhead imagery for dishes in the official depth splits only
    ids = []
    for s in a.splits:
        ids += [l.strip() for l in open(out / f"dish_ids/splits/depth_{s}_ids.txt") if l.strip()]
    ids = sorted(set(ids))
    if a.limit:
        ids = sorted(random.Random(0).sample(ids, min(a.limit, len(ids))))
    jobs = [(f"{a.base_url}/imagery/realsense_overhead/{d}/{IMG_FILES[m]}",
             out / "imagery" / "realsense_overhead" / d / IMG_FILES[m]) for d in ids for m in a.modalities]
    print(f"[2/2] {len(ids):,} dishes × {a.modalities} = {len(jobs):,} files")

    if a.dry_run:
        sample = random.Random(1).sample(jobs, min(40, len(jobs)))
        sizes = [s for s in (head_size(u) for u, _ in sample) if s]
        if sizes:
            est = sum(sizes) / len(sizes) * len(jobs)
            print(f"  estimated download: {est/1e9:.2f} GB (from {len(sizes)} sampled files)")
        else:
            print("  could not estimate size (HEAD requests failed)")
        return

    t0, done, nbytes, counts, failed = time.time(), 0, 0, {}, []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch, u, p): (u, p) for u, p in jobs}
        for f in as_completed(futs):
            st, n = f.result()
            key = st.split(":")[0]
            counts[key] = counts.get(key, 0) + 1
            nbytes += n if st == "ok" else 0
            done += 1
            if st != "ok" and st != "skip":
                failed.append((futs[f][0], st))
            if done % 200 == 0 or done == len(jobs):
                rate = nbytes / max(time.time() - t0, 1e-6) / 1e6
                print(f"  {done:,}/{len(jobs):,}  new {nbytes/1e9:.2f} GB  {rate:.1f} MB/s  {counts}", flush=True)

    log = out / "download_failures.txt"
    log.write_text("".join(f"{st}\t{u}\n" for u, st in failed))
    print(f"\ndone: {counts}. Failures/missing logged to {log} ({len(failed)})")
    print("missing = dish has no overhead image on the server; EDA.ipynb flags these under R1. "
          "error = network problem; just re-run the same command to resume.")
    print("Next: open EDA.ipynb and Run All.")


if __name__ == "__main__":
    main()
