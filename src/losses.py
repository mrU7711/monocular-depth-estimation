"""Loss functions for depth estimation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaleInvariantLoss(nn.Module):
    def __init__(self, lam=0.5):
        super().__init__()
        self.lam = lam

    def forward(self, pred, target):
        mask = target > 0
        if mask.sum() == 0:
            return torch.tensor(0.0)
        d = torch.log(pred[mask] + 1e-8) - torch.log(target[mask] + 1e-8)
        return torch.mean(d ** 2) - self.lam * (torch.mean(d) ** 2)


class GradientLoss(nn.Module):
    def forward(self, pred, target):
        dx_pred = pred[:, :, :, :-1] - pred[:, :, :, 1:]
        dy_pred = pred[:, :, :-1, :] - pred[:, :, 1:, :]
        dx_target = target[:, :, :, :-1] - target[:, :, :, 1:]
        dy_target = target[:, :, :-1, :] - target[:, :, 1:, :]
        return F.l1_loss(dx_pred, dx_target) + F.l1_loss(dy_pred, dy_target)
