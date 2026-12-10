"""Train on v1 train and select checkpoints and thresholds on validation."""
import argparse
import time

import numpy as np

from src.models import a2_probe
from src.data.problem_a import OUT, aligned_features, data, labels, run_id, save_json, save_probs
from src.eval.metrics import metrics, thresholds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", choices=["A1", "A2", "A3"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--weights", help="local ImageNet checkpoint or CLIP model directory")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    val = data("val")
    for seed in ([0] if args.model == "A3" else args.seeds):
        train = data("train", augment=args.model == "A1", seed=seed)
        run = run_id(args.model, seed)
        start = time.monotonic()
        if args.model == "A2":
            x, xv = aligned_features(train), aligned_features(val)
            w, b, epoch, history = a2_probe.fit(x, labels(train), seed, args.epochs, (xv, labels(val)))
            np.savez(OUT / f"{run}.npz", w=w, b=b, columns=np.array(train.ingr_columns))
            pred = a2_probe.predict(xv, w, b)
            config = dict(optimizer="AdamW", lr=.001, weight_decay=.0001, batch=64,
                          best_epoch=epoch, validation_mAP_by_epoch=history, patience=8,
                          backbone="DINOv2 ViT-B/14 frozen CLS", trainable_parameters=w.size + b.size,
                          loss="unweighted binary cross entropy", max_epochs=args.epochs)
        else:
            from src.models.vision_a import train_vision
            pred, config = train_vision(args, seed, train, val, run)
        elapsed = time.monotonic() - start
        cuts = thresholds(labels(val), pred)
        summary, per_label = metrics(val, pred, cuts)
        save_probs(run, "val", val, pred)
        save_json(OUT / f"{run}.json", dict(model=args.model, seed=seed, manifest="manifest_v1",
                  columns=val.ingr_columns, thresholds=cuts, val=summary, per_label_val=per_label,
                  config=config, fit_and_validation_seconds=elapsed))
        print(run, summary, flush=True)


if __name__ == "__main__":
    main()
