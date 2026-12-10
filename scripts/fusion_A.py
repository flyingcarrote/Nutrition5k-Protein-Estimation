"""Prepare leakage-aware training scores for the validation-selected deployable classifier."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.models.probe_oof import export_a2_oof
from src.data.problem_a import OUT, data, save_probs


def crossfit_resnet(run, batch, weights, device):
    """Fit each fold from ImageNet initialization for the locked seed-0 epoch budget."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset
    from src.models.vision_a import device_for, resnet, resnet_probs, save_state

    dev = device_for(device)
    torch.set_num_threads(3)
    base = data("train")
    rec = json.loads((OUT / f"{run}.json").read_text())
    cfg = rec["config"]
    groups = base.df.plate_group.to_numpy()
    probs = np.full((len(base), len(base.ingr_columns)), np.nan, np.float32)
    fold_ids = np.full(len(base), -1)
    for fold, (fit, held) in enumerate(GroupKFold(5).split(base.ids, groups=groups)):
        if set(groups[fit]) & set(groups[held]):
            raise ValueError("A plate appears in both parts of a fold")
        path = OUT / f"{run}_fold{fold}_held.npz"
        if path.exists():
            with np.load(path) as part:
                if part["ids"].tolist() != [base.ids[i] for i in held] or int(part["epochs"]) != cfg["best_epoch"]:
                    raise ValueError("Saved OOF fold differs from the locked run")
                probs[held] = part["p"]
        else:
            seed = rec["seed"]
            torch.manual_seed(seed)
            ds = data("train", augment=True, seed=seed)
            loader_rng = torch.Generator().manual_seed(seed)
            loader = DataLoader(Subset(ds, fit), batch_size=batch, shuffle=True, generator=loader_rng)
            model = resnet(weights or "default").to(dev)
            opt = torch.optim.AdamW([
                {"params": [p for n, p in model.named_parameters() if not n.startswith("fc.")], "lr": cfg["backbone_lr"]},
                {"params": model.fc.parameters(), "lr": cfg["head_lr"]}], weight_decay=cfg["weight_decay"])
            pos = ds.df.iloc[fit][ds.ingr_columns].sum().to_numpy(np.float32)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor((len(fit) - pos) / pos.clip(1), device=dev))
            resume_path = OUT / f"{run}_oof_resume.pt"
            first_epoch = 0
            if resume_path.exists():
                state = torch.load(resume_path, weights_only=False, map_location="cpu")
                if state["fold"] == fold:
                    model.load_state_dict(state["model"])
                    opt.load_state_dict(state["opt"])
                    ds.rng.bit_generator.state = state["aug_rng"]
                    loader_rng.set_state(state["rng"])
                    first_epoch = state["epoch"]
                del state
            for epoch in range(first_epoch + 1, cfg["best_epoch"] + 1):
                model.train()
                for items in loader:
                    opt.zero_grad(set_to_none=True)
                    loss = loss_fn(model(items["rgb"].to(dev)), items["ingr"].to(dev))
                    loss.backward()
                    opt.step()
                save_state(resume_path, dict(fold=fold, epoch=epoch, model=model.state_dict(),
                           opt=opt.state_dict(), aug_rng=ds.rng.bit_generator.state, rng=loader_rng.get_state()))
                print(f"OOF fold {fold+1}/5 epoch {epoch}/{cfg['best_epoch']}", flush=True)
            probs[held] = resnet_probs(model, Subset(base, held), batch, dev)
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, ids=[base.ids[i] for i in held], p=probs[held], epochs=cfg["best_epoch"])
            tmp.replace(path)
        fold_ids[held] = fold
    save_probs(run, "train_oof", base, probs)
    pd.DataFrame(dict(dish_id=base.ids, plate_group=groups, fold=fold_ids)).to_csv(
        OUT / f"{run}_oof_folds.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    selection = json.loads((OUT / "selection.json").read_text())
    run = selection["deployment_run"]
    if selection["champion"] == "A1":
        crossfit_resnet(run, args.batch, args.weights, args.device)
    elif selection["champion"] == "A2":
        export_a2_oof()
    else:
        from src.models.vision_a import clip_probs
        ds = data("train")
        save_probs(run, "train_zeroshot", ds, clip_probs(ds))


if __name__ == "__main__":
    main()
