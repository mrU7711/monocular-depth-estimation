"""Tests for depth losses."""

import pytest
import torch
from src.losses import ScaleInvariantLoss, GradientLoss

class TestLosses:
    def test_si_loss_zero(self):
        pred = torch.ones(1, 1, 4, 4)
        target = torch.ones(1, 1, 4, 4)
        loss = ScaleInvariantLoss()(pred, target)
        assert loss.item() < 1e-6

    def test_gradient_loss(self):
        pred = torch.randn(1, 1, 8, 8)
        target = torch.randn(1, 1, 8, 8)
        loss = GradientLoss()(pred, target)
        assert loss.item() > 0
