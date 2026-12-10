"""Freeze the validation choice, evaluate locked runs, and export plate-bootstrap CIs."""
import argparse
import json

import numpy as np
import pandas as pd

from src.models import a2_probe
from src.data.problem_a import OUT, MODEL_NAMES, aligned_features, data, labels, run_id, save_json, save_probs
from src.eval.metrics import metrics
from src.eval.bootstrap import bootstrap_map


def frozen_runs():
    runs = [run_id(m, s) for m in MODEL_NAMES for s in ([0] if m == "A3" else range(3))]
    records = {r: json.loads((OUT / f"{r}.json").read_text()) for r in runs}
    val = pd.DataFrame([dict(run=r, model=v["model"], seed=v["seed"], **v["val"]) for r, v in records.items()])
    family = val.groupby("model").mAP.mean()
    champion = str(family.idxmax())
    choice = dict(selection="highest mean validation macro-mAP across seeds",
                  mean_validation_mAP=family.to_dict(), champion=champion,
                  deployment_run=run_id(champion, 0), deployment_seed_policy="seed 0 fixed in advance",
                  validation_thresholds={r: records[r]["thresholds"] for r in runs})
    lock = OUT / "selection.json"
    if lock.exists() and json.loads(lock.read_text()) != choice:
        raise RuntimeError("Existing validation selection differs from the current records")
    save_json(lock, choice)
    return records, val


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    records, val = frozen_runs()
    test = data("test")
    y = labels(test)
    groups, g = np.unique(test.df.plate_group, return_inverse=True)
    rng = np.random.default_rng(2026)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=1000)[:, g]
    samples, rows = {}, []
    for run, record in records.items():
        model = record["model"]
        dest = OUT / f"{run}_test_probs.csv"
        if dest.exists():
            frame = pd.read_csv(dest, float_precision="round_trip").set_index("dish_id")
            if frame.columns.tolist() != test.ingr_columns or frame.index.tolist() != test.ids:
                raise ValueError(f"Invalid saved test file {run}")
            p = frame.to_numpy()
        elif model == "A2":
            with np.load(OUT / f"{run}.npz") as head:
                p = a2_probe.predict(aligned_features(test), head["w"], head["b"])
        elif model == "A3":
            from src.models.vision_a import clip_probs
            p = clip_probs(test)
        else:
            import torch
            from src.models.vision_a import device_for, resnet, resnet_probs
            torch.set_num_threads(3)
            dev = device_for(args.device)
            net = resnet()
            net.load_state_dict(torch.load(OUT / f"{run}.pt", weights_only=True, map_location="cpu"))
            p = resnet_probs(net.to(dev), test, args.batch, dev)
        if not dest.exists():
            save_probs(run, "test", test, p)
        result, by_label = metrics(test, p, record["thresholds"])
        boot = bootstrap_map(y, p, weights)
        record.update(test=result, per_label_test=by_label, test_mAP_CI95=np.quantile(boot, [.025, .975]).tolist())
        save_json(OUT / f"{run}.json", record)
        rows.append(dict(run=run, model=model, seed=record["seed"], **result))
        samples.setdefault(model, []).append(boot)
    tests = pd.DataFrame(rows)
    pd.concat([val.assign(split="val"), tests.assign(split="test")]).to_csv(OUT / "metrics_by_run.csv", index=False)
    summary = []
    for model, seeds in samples.items():
        block = tests[tests.model == model]
        row = {"model": model, "seeds": len(seeds), "val_mAP_mean": val[val.model == model].mAP.mean()}
        runs = [records[r] for r in block.run]
        row["max_training_epochs"] = runs[0]["config"].get("max_epochs", 0)
        row["trainable_parameters"] = runs[0]["config"]["trainable_parameters"]
        timed = [r for r in runs if not r["config"].get("resumed_after_epoch", 0)]
        row["complete_timing_runs"] = len(timed)
        row["fit_and_validation_seconds_mean"] = np.mean([r["fit_and_validation_seconds"] for r in timed]) if timed else np.nan
        for key in records[block.iloc[0].run]["test"]:
            row[key + "_mean"] = block[key].mean()
            row[key + "_sd"] = block[key].std(ddof=1)
        lower, upper = np.quantile(np.mean(seeds, axis=0), [.025, .975])
        row.update(mAP_CI95_low=lower, mAP_CI95_high=upper)
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUT / "model_comparison.csv", index=False)
    diff = np.mean(samples["A2"], axis=0) - np.mean(samples["A1"], axis=0)
    save_json(OUT / "paired_bootstrap.json", dict(contrast="A2 minus A1 test macro-mAP, mean across seeds",
              groups=len(groups), replicates=1000, seed=2026, point=float(
              tests[tests.model == "A2"].mAP.mean() - tests[tests.model == "A1"].mAP.mean()),
              percentile_CI95=np.quantile(diff, [.025, .975]).tolist()))


if __name__ == "__main__":
    main()
