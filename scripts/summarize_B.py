"""P3 · Collect every finished train_B.py run into one table (mean ± sample std over seeds).

    python scripts/summarize_B.py --results results/B
Writes results/B/summary_B.csv (one row per configuration) and prints a Markdown table.
Selection is by VALIDATION protein PMAE (proposal §6.3 champion rule); test columns are for reporting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

COLS = [("val", "protein_PMAE"), ("test", "protein_PMAE"), ("test", "protein_MAE"), ("test", "protein_R2"),
        ("test", "mass_PMAE"), ("test", "calories_PMAE"), ("test", "fat_PMAE"), ("test", "carb_PMAE"),
        ("test", "mean_PMAE")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/B")
    a = ap.parse_args(argv)
    res = Path(a.results)
    recs = []
    for f in sorted(res.glob("B_*.json")):
        d = json.loads(f.read_text())
        if d.get("status") != "done":
            continue
        r = {"config": d["run_id"].rsplit("_s", 1)[0], "seed": d["seed"], "params_M": d["params"] / 1e6,
             "cpu_ms": (d.get("cpu_latency") or {}).get("mean_ms"), "best_epoch": d["best_epoch"],
             "train_min": d["train_time_sec"] / 60}
        for s, k in COLS:
            r[f"{s}_{k}"] = d[s][k]
        off = d["test"].get("official") or {}
        r["test_official_protein_PMAE"] = off.get("protein_MAE_%")
        r7 = (d["test"].get("depth_holes_r7") or {}).get("flagged") or {}
        r["test_r7_protein_PMAE"] = r7.get("protein_PMAE")
        recs.append(r)
    if not recs:
        print("no finished runs found in", res)
        return
    df = pd.DataFrame(recs)
    num = [c for c in df.columns if c not in ("config", "seed")]
    g = df.groupby("config")
    mean, std = g[num].mean(), g[num].std()
    table = mean.round(2).astype(str) + " ± " + std.round(2).fillna(0).astype(str)
    table.insert(0, "seeds", g["seed"].apply(lambda s: ",".join(map(str, sorted(s)))))
    table = table.sort_values("val_protein_PMAE")
    out = pd.concat({"mean": mean, "std": std}, axis=1)
    out.insert(0, "seeds", g["seed"].apply(lambda s: ",".join(map(str, sorted(s)))))
    out.to_csv(res / "summary_B.csv")
    df.to_csv(res / "runs_B.csv", index=False)
    show = ["seeds", "val_protein_PMAE", "test_protein_PMAE", "test_protein_MAE", "test_mass_PMAE",
            "test_calories_PMAE", "test_r7_protein_PMAE", "params_M", "cpu_ms"]
    try:
        print(table[show].to_markdown())
    except ImportError:                    # tabulate not installed
        print(table[show].to_string())
    print(f"\nsaved {res / 'summary_B.csv'} and {res / 'runs_B.csv'}")


if __name__ == "__main__":
    main()
