"""Tests for depth model."""

import pytest
import torch
from src.model import DepthEstimationModel

class TestDepthModel:
    def test_output_shape(self):
        model = DepthEstimationModel(pretrained=False)
        x = torch.randn(2, 3, 256, 256)
        out = model(x)
        assert out.shape[0] == 2
        assert out.shape[1] == 1

    def test_output_range(self):
        model = DepthEstimationModel(pretrained=False)
        x = torch.randn(1, 3, 256, 256)
        out = model(x)
        assert out.min() >= 0
        assert out.max() <= 1
