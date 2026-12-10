"""P3 · CPU latency / parameter count for every model, and ONNX export for deployment (P5).

Latency follows proposal §6.4: CPU, batch 1, 224x224, mean of 100 runs after 10 warm-up runs, in ms.
Run it on ONE machine for all models so the numbers are comparable (the per-run numbers inside the
train_B.py JSONs were measured on whatever Colab CPU was assigned).

The ONNX graph is self-contained, so the demo does not need to know our normalisation:
    inputs : rgb   float32 [N,3,224,224], values in [0,1] (resize the photo to 224x224, divide by 255)
             depth float32 [N,1,224,224], values in [0,1]  (M2/M3: P1 height map; M4: pseudo-depth,
                                                            per-image min-max normalised)  -- not for M1
    output : nutr  float32 [N,5] = calories (kcal), mass, fat, carb, protein (g), clipped at 0
ImageNet normalisation, depth standardisation and target de-normalisation are baked into the graph.

    python scripts/bench_export.py --results results/B --manifest n5k/processed/manifest_v1.csv \
        --onnx B_M1_rgb_s0 B_M4_pdepth-late_s0
Writes <out>/latency_B.csv and <out>/onnx/<run_id>.onnx + <run_id>.json (preprocessing spec).
On Colab write to local disk (--out /content/bench) and copy to Drive afterwards.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from train_B import NUTR, Regressor  # noqa: E402

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Deployable(nn.Module):
    """Raw [0,1] inputs -> nutrients in kcal / g."""

    def __init__(self, model: Regressor, dnorm, t_mean, t_std):
        super().__init__()
        self.model = model
        self.register_buffer("im_mean", IMAGENET_MEAN.clone())
        self.register_buffer("im_std", IMAGENET_STD.clone())
        dm, ds = dnorm if dnorm else (0.0, 1.0)
        self.register_buffer("d_mean", torch.tensor(float(dm)))
        self.register_buffer("d_std", torch.tensor(float(ds)))
        self.register_buffer("t_mean", torch.tensor(t_mean, dtype=torch.float32))
        self.register_buffer("t_std", torch.tensor(t_std, dtype=torch.float32))

    def forward(self, rgb, depth=None):
        x = (rgb - self.im_mean) / self.im_std
        d = None if depth is None else (depth - self.d_mean) / self.d_std
        y = self.model(x, d) * self.t_std + self.t_mean
        return torch.clamp(y, min=0.0)


def load(ckpt_path: Path):
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = Regressor(st["fusion"], pretrained=False)
    m.load_state_dict(st["model"])
    return m.eval(), st


def latency(fn, runs=100, warmup=10):
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        t = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            t.append((time.perf_counter() - t0) * 1000)
    return float(np.mean(t)), float(np.std(t))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/B", help="folder with ckpt/*_best.pt")
    ap.add_argument("--out", default=None, help="where to write latency_B.csv and onnx/ (default: --results)")
    ap.add_argument("--manifest", required=True, help="manifest_v1.csv (manifest_meta.json must sit next to it)")
    ap.add_argument("--runs", nargs="*", default=None, help="run_ids to benchmark (default: every *_best.pt)")
    ap.add_argument("--onnx", nargs="*", default=[], help="run_ids to export to ONNX")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--da", action="store_true",
                    help="also time Depth Anything V2-Small on one 640x480 photo (the extra step M4 needs at deployment)")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    res = Path(a.results)
    out = Path(a.out) if a.out else res
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(a.manifest).with_name("manifest_meta.json").read_text())
    t_mean = [meta["target_stats"][t]["mean"] for t in NUTR]
    t_std = [meta["target_stats"][t]["std"] for t in NUTR]

    ckpts = sorted((res / "ckpt").glob("*_best.pt"))
    if a.runs:
        ckpts = [c for c in ckpts if c.name[: -len("_best.pt")] in a.runs]
    rows = []
    for c in ckpts:
        run_id = c.name[: -len("_best.pt")]
        m, st = load(c)
        dep = Deployable(m, st.get("dnorm"), t_mean, t_std).eval()
        rgb = torch.rand(1, 3, 224, 224)
        d = torch.rand(1, 1, 224, 224) if st["fusion"] != "none" else None
        mean_ms, std_ms = latency(lambda: dep(rgb, d), a.n)
        rows.append({"run_id": run_id, "fusion": st["fusion"], "params_M": sum(p.numel() for p in m.parameters()) / 1e6,
                     "cpu_ms_mean": mean_ms, "cpu_ms_std": std_ms, "threads": torch.get_num_threads(),
                     "cpu": platform.processor() or platform.machine(), "torch": torch.__version__})
        print(f"{run_id:32s} {rows[-1]['params_M']:6.1f} M params  {mean_ms:7.1f} ± {std_ms:.1f} ms")

        if run_id in a.onnx:
            od = out / "onnx"
            od.mkdir(parents=True, exist_ok=True)
            path = od / f"{run_id}.onnx"
            args, names = ((rgb, d), ["rgb", "depth"]) if d is not None else ((rgb,), ["rgb"])
            torch.onnx.export(dep, args, str(path), input_names=names, output_names=["nutr"],
                              dynamic_axes={**{n: {0: "N"} for n in names}, "nutr": {0: "N"}},
                              opset_version=17, dynamo=False)
            spec = {"run_id": run_id, "fusion": st["fusion"], "inputs": names, "output": "nutr",
                    "output_columns": list(NUTR), "units": ["kcal", "g", "g", "g", "g"],
                    "rgb": "RGB photo resized to 224x224 (no crop), float32 in [0,1], NCHW",
                    "depth": None if d is None else ("pseudo-depth from Depth Anything V2-Small, resized to 224x224, "
                                                     "per-image min-max to [0,1]" if st.get("dkey") == "pdepth"
                                                     else "P1 sensor height map (height224), [0,1]"),
                    "baked_in": "ImageNet normalisation, depth standardisation, target de-normalisation, clip at 0"}
            msg = ""
            try:
                import onnxruntime as ort
                sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                feeds = {"rgb": rgb.numpy()} | ({"depth": d.numpy()} if d is not None else {})
                with torch.inference_mode():
                    ref = dep(rgb, d).numpy()
                diff = float(np.abs(sess.run(None, feeds)[0] - ref).max())
                spec["max_abs_diff_vs_torch"] = diff
                ms, _ = latency(lambda: sess.run(None, feeds), a.n)
                spec["onnxruntime_cpu_ms"] = ms
                rows[-1]["onnx_cpu_ms"] = ms
                msg = f" | onnxruntime {ms:.1f} ms, max |diff| vs torch {diff:.2e}"
            except ImportError:
                msg = " | onnxruntime not installed, parity not checked"
            (od / f"{run_id}.json").write_text(json.dumps(spec, indent=1))
            print(f"  exported {path}{msg}")
    if a.da:
        from PIL import Image
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from run_pseudo_depth import MODEL_ID, infer, load_model
        proc, da = load_model(MODEL_ID, torch.device("cpu"))
        img = Image.fromarray((np.random.rand(480, 640, 3) * 255).astype(np.uint8))
        mean_ms, std_ms = latency(lambda: infer(proc, da, [img], torch.device("cpu")), min(a.n, 30), 3)
        rows.append({"run_id": "DepthAnythingV2-S (pseudo-depth step for M4)", "fusion": "-",
                     "params_M": sum(p.numel() for p in da.parameters()) / 1e6, "cpu_ms_mean": mean_ms,
                     "cpu_ms_std": std_ms, "threads": torch.get_num_threads(),
                     "cpu": platform.processor() or platform.machine(), "torch": torch.__version__})
        print(f"{'Depth Anything V2-S (640x480 photo)':32s} {rows[-1]['params_M']:6.1f} M params  {mean_ms:7.1f} ± {std_ms:.1f} ms"
              "  -> M4 end-to-end = this + the M4 row")
    if rows:
        pd.DataFrame(rows).to_csv(out / "latency_B.csv", index=False)
        print(f"saved {out / 'latency_B.csv'}")


if __name__ == "__main__":
    main()
