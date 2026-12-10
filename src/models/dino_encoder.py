"""Load converted DINOv2 weights with the positional grid used by P1's torch.hub cache."""
import math

import torch
from torch.nn import functional as F
from transformers import Dinov2Model


def load_encoder(weights=None):
    model = Dinov2Model.from_pretrained(weights or "facebook/dinov2-base")
    # Adapted from https://github.com/facebookresearch/dinov2/blob/main/dinov2/models/vision_transformer.py
    # The original ViT-B/14 applies a 0.1-patch offset when resizing positional embeddings.
    # Precompute that grid for the project's fixed 224px input.
    pos = model.embeddings.position_embeddings.detach()
    side = math.isqrt(pos.shape[1] - 1)
    grid = pos[:, 1:].reshape(1, side, side, pos.shape[-1]).permute(0, 3, 1, 2)
    target = 224 // model.config.patch_size
    resized = F.interpolate(grid, scale_factor=(target + .1) / side, mode="bicubic",
                            align_corners=False, recompute_scale_factor=False)
    pos224 = torch.cat([pos[:, :1], resized.flatten(2).transpose(1, 2)], dim=1)
    model.embeddings.position_embeddings = torch.nn.Parameter(pos224, requires_grad=False)
    return model.eval()
