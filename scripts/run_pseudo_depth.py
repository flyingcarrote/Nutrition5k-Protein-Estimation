"""P3 · Pseudo-depth for M4: Depth Anything V2-Small on every overhead RGB image (proposal §6.2).

Writes <data_root>/pseudo_depth/<dish_id>.npy: 224x224 float16, per-image min-max normalised to [0, 1],
larger = closer to the camera (Depth Anything outputs relative inverse depth). The 224x224 resize is
a plain resize of the whole frame (no crop), the same geometry as height224/ and the RGB input (D6),
so pixels line up with the sensor height map. Existing files are skipped, so a rerun resumes.

    python scripts/run_pseudo_depth.py --data_root /content/n5k                 # all dishes (~3.2k)
    python scripts/run_pseudo_depth.py --data_root /content/n5k --limit 10      # first look (week-1 task)

Model: https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf (Apache-2.0), loaded through
Hugging Face transformers' AutoModelForDepthEstimation.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


def load_model(name: str, device: torch.device):
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    processor = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForDepthEstimation.from_pretrained(name).to(device).eval()
    if device.type == "cuda":
        model = model.half()
    return processor, model


@torch.inference_mode()
def infer(processor, model, images: list[Image.Image], device, size: int = 224) -> np.ndarray:
    """images (same size) -> [B, size, size] float32, each min-max normalised to [0, 1]."""
    inputs = processor(images=images, return_tensors="pt")
    pv = inputs["pixel_values"].to(device, dtype=next(model.parameters()).dtype)
    pred = model(pixel_values=pv).predicted_depth                    # [B, h, w] relative inverse depth
    pred = F.interpolate(pred[:, None].float(), size=(size, size), mode="bilinear", align_corners=False)[:, 0]
    lo = pred.amin((1, 2), keepdim=True)
    hi = pred.amax((1, 2), keepdim=True)
    return ((pred - lo) / (hi - lo).clamp_min(1e-6)).cpu().numpy()


def main(argv=None, processor=None, model=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", required=True, help="folder with processed/ and imagery/")
    p.add_argument("--manifest", default=None, help="default: <data_root>/processed/manifest_v1.csv")
    p.add_argument("--out", default=None, help="default: <data_root>/pseudo_depth")
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)

    root = Path(a.data_root)
    out = Path(a.out) if a.out else root / "pseudo_depth"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.manifest or root / "processed" / "manifest_v1.csv", dtype={"dish_id": str})
    # every dish with an RGB file (kept or not), so P5 can also use dropped/flagged rows
    df = df[[(root / r).exists() for r in df["rgb_path"]]]
    todo = df[[not (out / f"{d}.npy").exists() for d in df["dish_id"]]]
    print(f"{len(df)} dishes with RGB, {len(df) - len(todo)} already done, {len(todo)} remaining -> {out}")
    if a.limit:
        todo = todo.head(a.limit)
    if todo.empty:
        return

    device = torch.device(a.device)
    if model is None:
        processor, model = load_model(a.model, device)

    def load(path):
        with Image.open(root / path) as im:
            return im.convert("RGB")

    t0, done = time.time(), 0
    ids, paths = todo["dish_id"].tolist(), todo["rgb_path"].tolist()
    with ThreadPoolExecutor(4) as ex:
        for s in range(0, len(ids), a.batch):
            b_ids = ids[s: s + a.batch]
            imgs = list(ex.map(load, paths[s: s + a.batch]))
            groups: dict[tuple, list[int]] = {}
            for i, im in enumerate(imgs):                      # batch only images of identical size
                groups.setdefault(im.size, []).append(i)
            for idx in groups.values():
                maps = infer(processor, model, [imgs[i] for i in idx], device, a.size)
                for i, m in zip(idx, maps):
                    np.save(out / f"{b_ids[i]}.npy", m.astype(np.float16))
            done += len(b_ids)
            if done % (a.batch * 20) < a.batch or done == len(ids):
                el = time.time() - t0
                print(f"{done}/{len(ids)}  {el:.0f}s elapsed, ~{el / done * (len(ids) - done):.0f}s left", flush=True)
    meta = {"model": a.model, "size": a.size, "normalisation": "per-image min-max to [0,1], larger = closer",
            "n_files": len(list(out.glob("*.npy"))), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": round(time.time() - t0, 1), "device": str(device)}
    (out.parent / "pseudo_depth_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
