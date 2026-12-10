"""P3 · Problem B training framework: M1–M4 protein (and 4 other nutrients) regression.

    M1  RGB ResNet-50 direct regression                        (B_M1_rgb_s{seed})
    M2  RGB-D early fusion: ResNet-50 with a 4-channel conv1    (B_M2_rgbd-early_s{seed})
    M3  RGB-D late fusion: RGB ResNet-50 + depth ResNet-18      (B_M3_rgbd-late_s{seed})
    M4  RGB + Depth Anything V2 pseudo-depth, same structure as
        the better of M2/M3 (--fusion early|late)              (B_M4_pdepth-{fusion}_s{seed})

Training setup follows proposal §6.4: 5 nutrients z-scored with train stats, equal-weight L1,
AdamW (backbone 1e-4 / heads 1e-3, wd 1e-4), 2-epoch warmup + cosine, batch 32, up to 60 epochs,
early stopping on validation protein MAE (patience 10), AMP on CUDA, seeds {0,1,2}.

Each run writes to --out (default results/B):
    {run_id}.json                config, per-epoch history, val/test metrics, official-script
                                 output, params, CPU latency, training time
    {run_id}_val_pred.csv        D9 format: dish_id,calories,mass,fat,carb,protein (raw units)
    {run_id}_test_pred.csv
    ckpt/{run_id}_best.pt        best weights (by val protein MAE)
    ckpt/{run_id}_last.pt        full training state while training; a rerun of the same command
                                 resumes from it (deleted once the run finishes)

Examples
    python train_B.py --model M1 --seed 0 --data_root /content/n5k
    python train_B.py --model M4 --fusion late --seed 0 --data_root /content/n5k
    python train_B.py --model M1 --seed 0 --split_col split_random        # §7.5 leakage run
    python train_B.py --model M1 --epochs 1 --limit 64 --no_pretrained --device cpu   # smoke test
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import shutil
import subprocess
import tempfile
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Subset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                       # src/ (P1's loader) sits next to this file
from src.data.dataset import NUTR, Nutrition5kDataset, write_groundtruth, write_predictions  # noqa: E402

PROTEIN = NUTR.index("protein")
OFFICIAL_SCRIPT = HERE / "eval" / "compute_eval_statistics.py"


# ----------------------------------------------------------------------------- models
def resnet(name: str, pretrained: bool):
    weights = {"resnet50": torchvision.models.ResNet50_Weights.IMAGENET1K_V2,
               "resnet18": torchvision.models.ResNet18_Weights.IMAGENET1K_V1}[name] if pretrained else None
    m = getattr(torchvision.models, name)(weights=weights)
    dim = m.fc.in_features
    m.fc = nn.Identity()
    return m, dim


def widen_conv1(m: nn.Module, in_ch: int) -> None:
    """Replace conv1 by an `in_ch`-channel conv. RGB filters are kept; every extra channel
    (or the only channel, for a depth-only stream) starts as the mean of the RGB filters (§6.3 M2)."""
    old = m.conv1
    new = nn.Conv2d(in_ch, old.out_channels, old.kernel_size, old.stride, old.padding, bias=False)
    with torch.no_grad():
        mean = old.weight.mean(1, keepdim=True)
        if in_ch == 1:
            new.weight.copy_(mean)
        else:
            new.weight[:, :3] = old.weight
            new.weight[:, 3:] = mean.expand(-1, in_ch - 3, -1, -1)
    m.conv1 = new


class Heads(nn.Module):
    """One FC(64) -> FC(1) head per nutrient, as in the Nutrition5k paper (§6.3 M1)."""

    def __init__(self, dim: int, n_out: int = len(NUTR), hidden: int = 64):
        super().__init__()
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(inplace=True),
                                                 nn.Linear(hidden, 1)) for _ in range(n_out))

    def forward(self, f):
        return torch.cat([h(f) for h in self.heads], 1)


class Regressor(nn.Module):
    """fusion: 'none' (RGB only), 'early' (4-channel input), 'late' (RGB R50 + depth R18)."""

    def __init__(self, fusion: str, pretrained: bool = True):
        super().__init__()
        self.fusion = fusion
        self.backbone, dim = resnet("resnet50", pretrained)
        if fusion == "early":
            widen_conv1(self.backbone, 4)
        elif fusion == "late":
            self.depth_backbone, ddim = resnet("resnet18", pretrained)
            widen_conv1(self.depth_backbone, 1)
            dim += ddim
        elif fusion != "none":
            raise ValueError(fusion)
        self.head = Heads(dim)

    def forward(self, rgb, d=None):
        if self.fusion == "none":
            f = self.backbone(rgb)
        elif self.fusion == "early":
            f = self.backbone(torch.cat([rgb, d], 1))
        else:
            f = torch.cat([self.backbone(rgb), self.depth_backbone(d)], 1)
        return self.head(f)


MODEL_SPECS = {   # model -> (depth modality or None, fusion, input tag)
    "M1": (None, "none", "rgb"),
    "M2": ("depth", "early", "rgbd-early"),
    "M3": ("depth", "late", "rgbd-late"),
    "M4": ("pdepth", None, "pdepth-{fusion}"),
}


# ----------------------------------------------------------------------------- data
_RGB_CACHE: dict[str, np.ndarray] = {}


def cache_rgb(ds: Nutrition5kDataset, threads: int = 8) -> None:
    """Decode + resize every RGB image once and keep it in RAM as uint8 (~150 KB per dish).
    PNG decoding is the bottleneck on Colab's 2 vCPUs; this makes epochs several times faster."""
    todo = [i for i in ds.ids if i not in _RGB_CACHE]
    if todo:
        def load(dish_id):
            x = ds._load_rgb(ds.df.loc[dish_id])
            return dish_id, np.round(x * 255).astype(np.uint8)
        with ThreadPoolExecutor(threads) as ex:
            for dish_id, arr in ex.map(load, todo):
                _RGB_CACHE[dish_id] = arr
    orig = ds._load_rgb

    def cached(row):
        a = _RGB_CACHE.get(row.name)
        return orig(row) if a is None else a.astype(np.float32) / 255.0
    ds._load_rgb = cached


def worker_init(_):
    info = torch.utils.data.get_worker_info()
    ds = info.dataset.dataset if isinstance(info.dataset, Subset) else info.dataset
    ds.rng = np.random.default_rng(torch.initial_seed() % 2**32)   # distinct augmentation per worker


def depth_stats(ds: Nutrition5kDataset, key: str, n: int = 256) -> tuple[float, float]:
    """Mean/std of the depth channel over up to n training dishes (used to standardise it)."""
    idx = np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int)
    vals = np.concatenate([ds.get_numpy(i)[key].ravel() for i in idx])
    return float(vals.mean()), float(vals.std() + 1e-6)


def make_loader(ds, batch, shuffle, workers, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=workers, drop_last=shuffle,
                      pin_memory=torch.cuda.is_available(), worker_init_fn=worker_init if workers else None,
                      generator=g, persistent_workers=workers > 0)


# ----------------------------------------------------------------------------- metrics
def metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    out = {}
    for k, n in enumerate(NUTR):
        err = np.abs(pred[:, k] - true[:, k])
        ss_res = ((pred[:, k] - true[:, k]) ** 2).sum()
        ss_tot = ((true[:, k] - true[:, k].mean()) ** 2).sum()
        out[f"{n}_MAE"] = float(err.mean())
        out[f"{n}_PMAE"] = float(100 * err.mean() / true[:, k].mean())
        out[f"{n}_R2"] = float(1 - ss_res / ss_tot)
    out["mean_PMAE"] = float(np.mean([out[f"{n}_PMAE"] for n in NUTR]))
    out["n"] = int(len(pred))
    return out


def run_official(gt_csv: Path, pred: np.ndarray, ids, tmp_dir: Path, name: str) -> dict | None:
    """Run the unmodified official script. It cannot parse a header row, so it gets a header-less copy."""
    if not OFFICIAL_SCRIPT.exists():
        print(f"[official] {OFFICIAL_SCRIPT} not found, skipped")
        return None
    tmp_dir.mkdir(parents=True, exist_ok=True)
    p = write_predictions(ids, pred, tmp_dir / f"{name}_noheader.csv", header=False)
    o = tmp_dir / f"{name}_official.json"
    subprocess.run([sys.executable, str(OFFICIAL_SCRIPT), str(gt_csv), str(p), str(o)], check=True)
    return json.loads(o.read_text())


@torch.no_grad()
def predict(model, loader, device, dkey, dnorm, amp):
    model.eval()
    ids, preds = [], []
    for b in loader:
        rgb = b["rgb"].to(device, non_blocking=True)
        d = ((b[dkey].to(device, non_blocking=True) - dnorm[0]) / dnorm[1]) if dkey else None
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(rgb, d)
        preds.append(out.float().cpu())
        ids += list(b["dish_id"])
    return ids, torch.cat(preds).numpy()


def cpu_latency(model, fusion, runs=100, warmup=10) -> dict:
    """§6.4: CPU, batch 1, 224x224, mean of 100 runs, milliseconds."""
    m = model.to("cpu").float().eval()
    rgb = torch.randn(1, 3, 224, 224)
    d = torch.randn(1, 1, 224, 224) if fusion != "none" else None
    with torch.inference_mode():
        for _ in range(warmup):
            m(rgb, d)
        t = []
        for _ in range(runs):
            t0 = time.perf_counter()
            m(rgb, d)
            t.append((time.perf_counter() - t0) * 1000)
    return {"mean_ms": float(np.mean(t)), "std_ms": float(np.std(t)), "runs": runs,
            "threads": torch.get_num_threads(), "cpu": platform.processor() or platform.machine(),
            "note": "re-measure on one shared machine for the final table"}


# ----------------------------------------------------------------------------- robust writes
# Writing straight to a Google Drive mount sometimes fails on Colab ("Operation not supported").
# Every output is therefore written to local disk first and then copied to --out with retries.
LOCAL = Path(tempfile.gettempdir()) / "train_B_local"


def publish(local: Path, dst: Path, retries: int = 5, required: bool = False) -> bool:
    for k in range(retries):
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local, dst)
            return True
        except OSError as e:
            print(f"[warn] copy to {dst} failed ({e}); retry {k + 1}/{retries} in {5 * (k + 1)}s", flush=True)
            time.sleep(5 * (k + 1))
    msg = f"could not write {dst}; a local copy is kept at {local}"
    if required:
        raise OSError(msg)
    print("[warn] " + msg, flush=True)
    return False


def save_torch(obj, dst: Path, **kw) -> bool:
    local = LOCAL / dst.name
    local.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, local)
    return publish(local, dst, **kw)


def save_json(obj, dst: Path, **kw) -> bool:
    local = LOCAL / dst.name
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(json.dumps(obj, indent=1))
    return publish(local, dst, **kw)


# ----------------------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODEL_SPECS))
    p.add_argument("--fusion", choices=["early", "late"], default="late", help="M4 only: structure to reuse")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_root", default=None, help="folder that contains processed/, imagery/, height224/")
    p.add_argument("--manifest", default=None, help="default: <data_root>/processed/manifest_v1.csv")
    p.add_argument("--pseudo_depth_dir", default=None, help="default: <data_root>/pseudo_depth")
    p.add_argument("--split_col", default="split", choices=["split", "split_random"])
    p.add_argument("--out", default=str(HERE / "results" / "B"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr_backbone", type=float, default=1e-4)
    p.add_argument("--lr_head", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--protein_weight", type=float, default=1.0, help="§6.4 optional iteration: 2")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--no_cache", action="store_true", help="do not pre-load RGB into RAM")
    p.add_argument("--no_pretrained", action="store_true", help="random init (smoke tests only)")
    p.add_argument("--no_latency", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="use only the first N dishes per split (smoke tests)")
    p.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint and start over")
    p.add_argument("--tag", default="", help="extra suffix for the run_id")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    dkey, fusion, tag = MODEL_SPECS[a.model]
    fusion = fusion or a.fusion
    tag = tag.format(fusion=fusion) + ("-randsplit" if a.split_col == "split_random" else "") + a.tag
    run_id = f"B_{a.model}_{tag}_s{a.seed}"
    out = Path(a.out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    last_ckpt, best_ckpt, summary = out / "ckpt" / f"{run_id}_last.pt", out / "ckpt" / f"{run_id}_best.pt", out / f"{run_id}.json"
    try:
        finished = summary.exists() and json.loads(summary.read_text()).get("status") == "done"
    except (OSError, ValueError):
        finished = False
    if finished and not a.fresh:
        print(f"{run_id} already finished ({summary}); use --fresh to retrain")
        return
    print(f"=== {run_id} ===")

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device(a.device)
    amp = device.type == "cuda" and not a.no_amp

    root = Path(a.data_root) if a.data_root else None
    manifest = a.manifest or (str(root / "processed" / "manifest_v1.csv") if root else "n5k/processed/manifest_v1.csv")
    mods = ("rgb",) + ((dkey,) if dkey else ())
    kw = dict(manifest=manifest, modalities=mods, normalize_targets=True, split_col=a.split_col,
              data_root=a.data_root, pseudo_depth_dir=a.pseudo_depth_dir)
    ds = {s: Nutrition5kDataset(split=s, augment=(s == "train"), seed=a.seed, **kw) for s in ("train", "val", "test")}
    if a.limit:
        for s, d in ds.items():
            keep = d.ids[: a.limit]
            d.df, d.ids, d._Y = d.df.loc[keep], keep, d._Y[: len(keep)]
    print({s: len(d) for s, d in ds.items()}, "| inputs:", mods, "| fusion:", fusion)
    if not a.no_cache:
        t0 = time.time()
        for d in ds.values():
            cache_rgb(d)
        print(f"cached {len(_RGB_CACHE)} RGB images in {time.time() - t0:.0f}s")

    dnorm = None
    if dkey:
        ds["train"].augment = False
        dnorm = depth_stats(ds["train"], dkey)
        ds["train"].augment = True
        print(f"{dkey} channel mean/std = {dnorm[0]:.4f} / {dnorm[1]:.4f}")

    train_dl = make_loader(ds["train"], a.batch, True, a.workers, a.seed)
    val_dl = make_loader(ds["val"], a.batch, False, a.workers, a.seed)
    test_dl = make_loader(ds["test"], a.batch, False, a.workers, a.seed)

    model = Regressor(fusion, pretrained=not a.no_pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    head_params = list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": a.lr_backbone},
                             {"params": head_params, "lr": a.lr_head}], weight_decay=a.wd)
    spe = len(train_dl)
    warm, total = a.warmup * spe, a.epochs * spe

    def lr_lambda(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    w = torch.ones(len(NUTR), device=device)
    w[PROTEIN] = a.protein_weight

    start, best, best_epoch, bad, history, train_time = 0, float("inf"), -1, 0, [], 0.0
    st = None
    if last_ckpt.exists() and not a.fresh:
        try:
            st = torch.load(last_ckpt, map_location=device, weights_only=False)
        except Exception as e:                 # e.g. a half-written file after a Drive error
            print(f"[warn] could not read {last_ckpt} ({e}); starting this run from scratch")
    if st is not None:
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start, best, best_epoch, bad = st["epoch"] + 1, st["best"], st["best_epoch"], st["bad"]
        history, train_time = st["history"], st["train_time"]
        torch.set_rng_state(st["torch_rng"]); np.random.set_state(st["np_rng"])
        train_dl.generator.manual_seed(a.seed + start)
        print(f"resumed from epoch {start} (best val protein MAE {best:.2f} g at epoch {best_epoch})")

    best_state = None                          # best weights kept in RAM as well (final evaluation uses them)
    for epoch in range(start, a.epochs):
        if bad >= a.patience:
            break
        t0 = time.time()
        model.train()
        tot, nb = 0.0, 0
        for b in train_dl:
            rgb = b["rgb"].to(device, non_blocking=True)
            y = b["targets"].to(device, non_blocking=True)
            d = ((b[dkey].to(device, non_blocking=True) - dnorm[0]) / dnorm[1]) if dkey else None
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                pred = model(rgb, d)
            loss = ((pred.float() - y).abs() * w).sum(1).mean() / w.sum()   # weighted mean L1 over nutrients
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item(); nb += 1
        ids, vp = predict(model, val_dl, device, dkey, dnorm, amp)
        vp = np.clip(ds["val"].denormalize(vp), 0, None)
        vm = metrics(vp, ds["val"].df.loc[ids, list(NUTR)].to_numpy(np.float32))
        dt = time.time() - t0
        train_time += dt
        improved = vm["protein_MAE"] < best
        if improved:
            best, best_epoch, bad = vm["protein_MAE"], epoch, 0
            best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
            save_torch({"model": best_state, "fusion": fusion, "dkey": dkey, "dnorm": dnorm,
                        "run_id": run_id, "epoch": epoch, "args": vars(a)}, best_ckpt)
        else:
            bad += 1
        history.append({"epoch": epoch, "train_l1": tot / max(nb, 1), "val_protein_MAE": vm["protein_MAE"],
                        "val_protein_PMAE": vm["protein_PMAE"], "val_mass_PMAE": vm["mass_PMAE"],
                        "val_mean_PMAE": vm["mean_PMAE"], "lr_head": opt.param_groups[1]["lr"], "sec": dt})
        print(f"ep {epoch:02d} | train L1 {tot / max(nb, 1):.4f} | val protein MAE {vm['protein_MAE']:.2f} g "
              f"PMAE {vm['protein_PMAE']:.1f}% | mass PMAE {vm['mass_PMAE']:.1f}% | {dt:.0f}s" + (" *" if improved else ""))
        save_torch({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "best_epoch": best_epoch,
                    "bad": bad, "history": history, "train_time": train_time,
                    "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state()}, last_ckpt, retries=2)
        save_json({"run_id": run_id, "status": "training", "epoch": epoch, "best_epoch": best_epoch,
                   "history": history}, summary, retries=2)
    stopped = "early_stop" if bad >= a.patience else "max_epochs"
    print(f"training finished ({stopped}); best epoch {best_epoch}, val protein MAE {best:.2f} g")

    # ---- final evaluation with the best weights
    if best_state is None:                     # resumed after the best epoch: read it back from disk
        best_state = torch.load(best_ckpt, map_location="cpu", weights_only=False)["model"]
    model.load_state_dict(best_state)
    res = {}
    for s in ("val", "test"):
        dl = val_dl if s == "val" else test_dl
        ids, p = predict(model, dl, device, dkey, dnorm, amp)
        p = np.clip(ds[s].denormalize(p), 0, None)
        true = ds[s].df.loc[ids, list(NUTR)].to_numpy(np.float32)
        pred_csv = write_predictions(ids, p, LOCAL / f"{run_id}_{s}_pred.csv")
        publish(Path(pred_csv), out / f"{run_id}_{s}_pred.csv", required=True)
        m = metrics(p, true)
        if s == "test" and "flag_r7_depth_holes" in ds[s].df:
            flag = ds[s].df.loc[ids, "flag_r7_depth_holes"].to_numpy() == 1
            m["depth_holes_r7"] = {"flagged": metrics(p[flag], true[flag]) if flag.any() else None,
                                   "rest": metrics(p[~flag], true[~flag])}
        gt = LOCAL / "official" / f"gt_{a.split_col}_{s}.csv"
        if not a.limit:
            gt.parent.mkdir(parents=True, exist_ok=True)
            write_groundtruth(manifest, s, gt, split_col=a.split_col)
            m["official"] = run_official(gt, p, ids, LOCAL / "official", f"{run_id}_{s}")
        res[s] = m
        print(f"[{s}] protein MAE {m['protein_MAE']:.2f} g | PMAE {m['protein_PMAE']:.1f}% | R2 {m['protein_R2']:.3f}"
              + (f" | official protein PMAE {m['official']['protein_MAE_%']:.1f}%" if m.get("official") else ""))

    lat = None if a.no_latency else cpu_latency(model, fusion)
    if lat:
        print(f"CPU latency {lat['mean_ms']:.1f} ms (batch 1, {lat['threads']} threads) | params {n_params / 1e6:.1f} M")
    save_json({"run_id": run_id, "status": "done", "model": a.model, "fusion": fusion, "inputs": list(mods),
               "seed": a.seed, "split_col": a.split_col, "config": vars(a), "depth_norm": dnorm,
               "params": n_params, "train_time_sec": train_time, "best_epoch": best_epoch, "stopped": stopped,
               "val": res["val"], "test": res["test"], "cpu_latency": lat, "history": history,
               "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
              summary, required=True)
    try:
        last_ckpt.unlink(missing_ok=True)      # resume state no longer needed; keeps Drive usage to ~100 MB per run
    except OSError as e:
        print(f"[warn] could not delete {last_ckpt} ({e}); you can delete it by hand")
    (LOCAL / last_ckpt.name).unlink(missing_ok=True)
    print(f"saved {summary}")


if __name__ == "__main__":
    main()
