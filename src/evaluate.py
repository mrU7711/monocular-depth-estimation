"""Depth estimation metrics."""

import torch
import numpy as np


def compute_depth_metrics(pred, target):
    mask = target > 0
    if mask.sum() == 0:
        return {}
    pred_m = pred[mask]
    tgt_m = target[mask]
    abs_rel = torch.mean(torch.abs(pred_m - tgt_m) / tgt_m).item()
    rmse = torch.sqrt(torch.mean((pred_m - tgt_m) ** 2)).item()
    ratio = torch.max(pred_m / tgt_m, tgt_m / pred_m)
    delta1 = (ratio < 1.25).float().mean().item()
    return {"abs_rel": abs_rel, "rmse": rmse, "delta1": delta1}
