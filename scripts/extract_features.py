"""Rebuild P2's RGB feature caches for the v1 dishes, aligned by dish_id."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.problem_a import CACHE, OUT, data
from src.models.vision_a import CLIP_CACHE, cache_clip, device_for


@torch.inference_mode()
def extract_dino(path, weights, batch, device):
    from src.models.dino_encoder import load_encoder
    net = load_encoder(weights).to(device)
    ids, feats = [], []
    for split in ["train", "val", "test"]:
        for item in DataLoader(data(split), batch_size=batch):
            output = net(item["rgb"].to(device)).last_hidden_state[:, 0]
            feats.append(output.cpu().numpy())
            ids.extend(item["dish_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=np.array(ids), feats=np.concatenate(feats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["A2", "A3"])
    parser.add_argument("--weights")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = device_for(args.device)
    if args.model == "A2":
        extract_dino(CACHE, args.weights, args.batch, device)
    else:
        cache_clip(args.weights, args.batch, device)
        print(CLIP_CACHE)
