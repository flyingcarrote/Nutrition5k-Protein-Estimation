"""Export five-fold, plate-grouped A2 training predictions for P4's fusion model."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.models import a2_probe
from src.data.problem_a import OUT, aligned_features, data, labels, run_id, save_probs


def export_a2_oof():
    ds = data("train")
    run = run_id("A2", 0)
    config = json.loads((OUT / f"{run}.json").read_text())
    epochs = config["config"]["best_epoch"]
    x, y = aligned_features(ds), labels(ds)
    probs = np.full_like(y, np.nan)
    folds = np.full(len(ds), -1)
    groups = ds.df["plate_group"].to_numpy()
    for fold, (fit, held) in enumerate(GroupKFold(5).split(x, groups=groups)):
        if set(groups[fit]) & set(groups[held]):
            raise ValueError("Plate crosses the training-fold boundary")
        w, b, _, _ = a2_probe.fit(x[fit], y[fit], 0, epochs)
        probs[held] = a2_probe.predict(x[held], w, b)
        folds[held] = fold
    save_probs(run, "train_oof", ds, probs)
    pd.DataFrame(dict(dish_id=ds.ids, plate_group=groups, fold=folds)).to_csv(
        OUT / f"{run}_oof_folds.csv", index=False)


if __name__ == "__main__":
    export_a2_oof()
