"""Image models use P1's whole-plate resize and manifest labels."""
from contextlib import nullcontext
from pathlib import Path
import os

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score

from src.data.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.data.problem_a import OUT, data, labels

CLIP_ID = "openai/clip-vit-base-patch16"
CLIP_CACHE = OUT / "clip_vitb16_features.npz"
NEUTRAL = "a photo of a dish"
PROMPT = "a photo of a dish containing {}"


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def resnet(weights=None):
    from torchvision.models import ResNet50_Weights, resnet50
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if weights == "default" else None)
    if weights and weights != "default":
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    model.fc = nn.Linear(model.fc.in_features, 30)
    return model


@torch.inference_mode()
def resnet_probs(model, dataset, batch, device):
    model.eval()
    pred = []
    for item in DataLoader(dataset, batch_size=batch):
        x = item["rgb"].to(device)
        pred.append(model(x).float().sigmoid().cpu().numpy())
    return np.concatenate(pred)


def save_state(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def fit_resnet(args, seed, train, val, run):
    device = device_for(args.device)
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    model = resnet(args.weights or "default").to(device)
    opt = torch.optim.AdamW([{"params": [v for n, v in model.named_parameters() if not n.startswith("fc.")],
                              "lr": 1e-4}, {"params": model.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.as_tensor(train.pos_weight, device=device))
    rng = torch.Generator().manual_seed(seed)
    batches = DataLoader(train, batch_size=args.batch, shuffle=True, generator=rng)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    checkpoint = OUT / f"{run}.pt"
    resume = OUT / f"{run}_resume.pt"
    history, best_epoch, best_score = [], 0, -1.
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        if state["batch"] != args.batch or state["ids"] != train.ids or state["seed"] != seed:
            raise ValueError("The unfinished A1 run uses a different configuration")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        history, best_epoch, best_score = state["history"], state["best_epoch"], state["best_score"]
        rng.set_state(state["loader_rng"])
        train.rng.bit_generator.state = state["aug_rng"]
        scaler.load_state_dict(state["scaler"])
        del state
    resumed_after = len(history)
    print(f"{run} | {device} | batch {args.batch} | starting after epoch {len(history)}", flush=True)
    for epoch in range(len(history) + 1, args.epochs + 1):
        if history and len(history) - best_epoch >= 8:
            break
        model.train()
        for i, item in enumerate(batches):
            x = item["rgb"].to(device)
            y = item["ingr"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda") if device.type == "cuda" else nullcontext():
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if i == 0 and epoch == 1:
                print(f"first batch loss {loss.item():.4f}", flush=True)
        p = resnet_probs(model, val, args.batch, device)
        score = float(average_precision_score(labels(val), p))
        history.append(score)
        if score > best_score:
            best_epoch, best_score = epoch, score
            save_state(checkpoint, model.state_dict())
        save_state(resume, dict(model=model.state_dict(), opt=opt.state_dict(), history=history,
                   best_epoch=best_epoch, best_score=best_score, loader_rng=rng.get_state(),
                   aug_rng=train.rng.bit_generator.state, scaler=scaler.state_dict(),
                   batch=args.batch, seed=seed, ids=train.ids))
        print(f"{run} epoch {epoch}/{args.epochs} val mAP {score:.4f} (best {best_score:.4f})", flush=True)
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    p = resnet_probs(model, val, args.batch, device)
    config = dict(backbone="ResNet-50 ImageNet1K V2", optimizer="AdamW",
                  backbone_lr=.0001, head_lr=.001, weight_decay=.0001, batch=args.batch,
                  max_epochs=args.epochs, patience=8, best_epoch=best_epoch,
                  validation_mAP_by_epoch=history, loss="train neg/pos weighted BCE",
                  trainable_parameters=sum(v.numel() for v in model.parameters()),
                  device=str(device), amp=scaler.is_enabled(), resumed_after_epoch=resumed_after,
                  timing_scope="current invocation, including validation")
    return p, config


def clip_normalize(x):
    def channels(v):
        return torch.as_tensor(v, dtype=x.dtype, device=x.device).reshape(1, 3, 1, 1)
    rgb = x * channels(IMAGENET_STD) + channels(IMAGENET_MEAN)
    return (rgb - channels([.48145466, .4578275, .40821073])) / channels([.26862954, .26130258, .27577711])


@torch.inference_mode()
def cache_clip(weights, batch, device):
    from transformers import CLIPModel, CLIPTokenizer
    model = CLIPModel.from_pretrained(weights or CLIP_ID).to(device).eval()
    tokenizer = CLIPTokenizer.from_pretrained(weights or CLIP_ID)
    train = data("train")
    prompts = [PROMPT.format(n) for n in train.meta["ingr_names"]] + [NEUTRAL]
    tokens = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    txt = nn.functional.normalize(model.get_text_features(**tokens)).cpu().numpy()
    ids, feats = [], []
    for split in ("train", "val", "test"):
        dataset = data(split)
        for items in DataLoader(dataset, batch_size=batch):
            x = clip_normalize(items["rgb"].to(device))
            feats.append(nn.functional.normalize(model.get_image_features(x)).cpu().numpy())
            ids.extend(items["dish_id"])
        print(f"CLIP encoder cached {split} images", flush=True)
    tmp = CLIP_CACHE.with_suffix(".tmp.npz")
    np.savez(tmp, ids=ids, feats=np.concatenate(feats), text=txt, prompts=prompts,
             columns=train.ingr_columns, logit_scale=float(model.logit_scale.exp().item()))
    tmp.replace(CLIP_CACHE)


def clip_probs(dataset):
    from scipy.special import expit
    import pandas as pd
    with np.load(CLIP_CACHE) as archive:
        loc = pd.Index(archive["ids"]).get_indexer(dataset.ids)
        if (loc < 0).any() or archive["columns"].tolist() != dataset.ingr_columns:
            raise ValueError("CLIP cache does not match dataset")
        sims = archive["feats"][loc] @ archive["text"].T
        return expit(archive["logit_scale"] * (sims[:, :-1] - sims[:, -1:]))


def train_vision(args, seed, train, val, run):
    if args.model == "A1":
        return fit_resnet(args, seed, train, val, run)
    dev = device_for(args.device)
    torch.set_num_threads(3)
    if not CLIP_CACHE.exists():
        cache_clip(args.weights, args.batch, dev)
    config = dict(backbone=CLIP_ID, prompt=PROMPT, reference_prompt=NEUTRAL,
                  ingredient_names=train.meta["ingr_names"],
                  score="sigmoid(logit_scale * (positive cosine - reference cosine))",
                  trainable_parameters=0, device=str(dev), batch=args.batch)
    return clip_probs(val), config
