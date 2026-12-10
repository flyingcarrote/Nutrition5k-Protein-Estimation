"""P4 · extract frozen visual features from P3's trained checkpoints (run on Colab, GPU).

For every checkpoint results/B/ckpt/B_{M1_rgb, M3_rgbd-late, M4_pdepth-late}_s{0,1,2}_best.pt this
writes features/p3_<tag>_s<seed>.npz with
    ids    dish_id of every kept train / val / test dish (3,131)
    feats  the vector that P3's regression head sees: M1 -> backbone(rgb) [2048];
           M3 / M4 -> cat(backbone(rgb), depth_backbone(depth)) [2560]   (float16)
following P3's HANDOFF ("P4 | Reusing the M3 structure"). No augmentation; depth standardised with
the checkpoint's own dnorm, exactly as in P3's predict().

Self-check: P3's own head is applied to the extracted features and compared with P3's saved
validation predictions. The max protein difference is printed; it should be well under 1 g (P3 used
fp16 autocast, we use fp32, so tiny differences are expected).

    python scripts/extract_p3_features.py --data_root /content/n5k --p3_dir "/content/drive/MyDrive/Computer Vision/P3" \
        --p1_src "/content/drive/MyDrive/Computer Vision/P1/src" --out features
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CKPTS = {"rgb": ("M1", "rgb", None), "rgbd-late": ("M3", "rgbd-late", "depth"), "pdepth-late": ("M4", "pdepth-late", "pdepth")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="folder with processed/, imagery/, height224/, pseudo_depth/")
    ap.add_argument("--p3_dir", required=True, help="P3 folder (train_B.py, results/B/ckpt, results/B/*_val_pred.csv)")
    ap.add_argument("--p1_src", required=True, help="P1's src/ folder (the shared Dataset)")
    ap.add_argument("--out", default="features")
    ap.add_argument("--feats", nargs="+", default=list(CKPTS), choices=list(CKPTS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args(argv)

    # P3's train_B.py imports `src.data.dataset` from the folder it sits in: give it P1's src/ next to it.
    code = Path(tempfile.gettempdir()) / "p3_code"
    if code.exists():
        shutil.rmtree(code)
    code.mkdir(parents=True)
    shutil.copy(Path(a.p3_dir) / "train_B.py", code / "train_B.py")
    shutil.copytree(a.p1_src, code / "src")
    sys.path.insert(0, str(code))
    from train_B import Regressor                      # noqa: E402
    from src.data.dataset import NUTR, Nutrition5kDataset  # noqa: E402

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)
    root = Path(a.data_root)
    manifest = root / "processed" / "manifest_v1.csv"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ckdir = Path(a.p3_dir) / "results" / "B" / "ckpt"

    # ---- load every input once into RAM (PNG decoding is the slow part on Colab)
    need = {CKPTS[f][2] for f in a.feats} - {None}
    ds = {s: Nutrition5kDataset(manifest=str(manifest), split=s, modalities=("rgb", *sorted(need)),
                                augment=False, data_root=str(root)) for s in ("train", "val", "test")}
    ids, arrays = [], {k: [] for k in ("rgb", *sorted(need))}
    t0 = time.time()
    for s, d in ds.items():
        with ThreadPoolExecutor(8) as ex:
            for x in ex.map(d.get_numpy, range(len(d))):
                ids.append(x["dish_id"])
                for k in arrays:
                    arrays[k].append(x[k].astype(np.float16))
    arrays = {k: np.stack(v) for k, v in arrays.items()}
    print(f"loaded {len(ids)} dishes {dict((k, v.shape) for k, v in arrays.items())} in {time.time() - t0:.0f}s")
    split_of = {i: s for s, d in ds.items() for i in d.ids}
    val_ix = np.array([k for k, i in enumerate(ids) if split_of[i] == "val"])
    import json                                     # z-score stats used by P3's heads (manifest_meta.json)
    ts = json.loads((manifest.parent / "manifest_meta.json").read_text())["target_stats"]
    target_mean = np.array([ts[n]["mean"] for n in NUTR], np.float32)
    target_std = np.array([ts[n]["std"] for n in NUTR], np.float32)

    for ft in a.feats:
        mname, tag, dkey = CKPTS[ft]
        for seed in a.seeds:
            ck_path = ckdir / f"B_{mname}_{tag}_s{seed}_best.pt"
            dst = out / f"p3_{ft}_s{seed}.npz"
            if dst.exists():
                print(f"[skip] {dst} exists"); continue
            if not ck_path.exists():
                print(f"[missing] {ck_path}"); continue
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            m = Regressor(ck["fusion"], pretrained=False)
            m.load_state_dict(ck["model"]); m.to(dev).eval()
            dnorm = ck.get("dnorm")
            feats = []
            with torch.inference_mode():
                for i in range(0, len(ids), a.batch):
                    rgb = torch.from_numpy(arrays["rgb"][i:i + a.batch].astype(np.float32)).to(dev)
                    if dkey:
                        d = torch.from_numpy(arrays[dkey][i:i + a.batch].astype(np.float32)).to(dev)
                        d = (d - dnorm[0]) / dnorm[1]
                        f = torch.cat([m.backbone(rgb), m.depth_backbone(d)], 1)
                    else:
                        f = m.backbone(rgb)
                    feats.append(f.float().cpu())
                F = torch.cat(feats)
                head_out = m.head(F[val_ix].to(dev)).cpu().numpy()
            # ---- self-check against P3's saved validation predictions
            pred = np.clip(head_out * target_std + target_mean, 0, None)
            ref = pd.read_csv(Path(a.p3_dir) / "results" / "B" / f"B_{mname}_{tag}_s{seed}_val_pred.csv",
                              dtype={"dish_id": str}).set_index("dish_id")
            vid = [ids[k] for k in val_ix]
            diff = np.abs(pred[:, NUTR.index("protein")] - ref.loc[vid, "protein"].to_numpy())
            status = "OK" if diff.max() < 1.0 else "CHECK"
            print(f"{dst.name}: feats {tuple(F.shape)} | self-check vs P3 val protein: max |diff| {diff.max():.3f} g, "
                  f"mean {diff.mean():.4f} g -> {status}", flush=True)
            np.savez_compressed(dst, ids=np.array(ids), feats=F.numpy().astype(np.float16))
            del m, ck
            if dev.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
