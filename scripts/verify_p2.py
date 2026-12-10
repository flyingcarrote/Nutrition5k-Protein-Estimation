"""Verify P2's frozen model selection and downstream files without refitting."""
from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.problem_a import OUT, data, run_id
from src.eval.metrics import metrics


def load_scores(run, suffix, ds):
    path = OUT / f"{run}_{suffix}_probs.csv"
    frame = pd.read_csv(path, float_precision="round_trip")
    if frame.columns.tolist() != ["dish_id", *ds.ingr_columns] or frame.dish_id.tolist() != ds.ids:
        raise ValueError(f"Invalid labels, duplicate IDs or wrong split in {path}")
    scores = frame.iloc[:, 1:].to_numpy()
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError(f"Invalid scores in {path}")
    return scores


def main():
    selection = json.loads((OUT / "selection.json").read_text())
    val, test, train = data("val"), data("test"), data("train")
    for model in ("A1", "A2", "A3"):
        for seed in ([0] if model == "A3" else range(3)):
            run = run_id(model, seed)
            record = json.loads((OUT / f"{run}.json").read_text())
            for split, ds in [("val", val), ("test", test)]:
                scores = load_scores(run, split, ds)
                actual, _ = metrics(ds, scores, record["thresholds"])
                for key, v in actual.items():
                    if not np.isclose(v, record[split][key], atol=1e-7):
                        raise ValueError(f"{run} {split} {key} did not reproduce")
    deploy = selection["deployment_run"]
    if selection["champion"] == "A3":
        load_scores(deploy, "train_zeroshot", train)
    else:
        load_scores(deploy, "train_oof", train)
        folds = pd.read_csv(OUT / f"{deploy}_oof_folds.csv")
        if (folds.dish_id.tolist() != train.ids or folds.fold.nunique() != 5
                or folds.groupby("plate_group").fold.nunique().max() != 1):
            raise ValueError("Missing or overlapping OOF predictions")
    print("7 runs, 14 validation/test CSVs, metrics and downstream training scores verified.")


if __name__ == "__main__":
    main()
