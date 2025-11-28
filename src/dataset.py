"""Depth estimation dataset."""

import torch
from torch.utils.data import Dataset
import numpy as np


class SyntheticDepthDataset(Dataset):
    def __init__(self, n=200, size=256):
        self.n = n
        self.size = size

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        np.random.seed(idx)
        img = np.random.randn(3, self.size, self.size).astype(np.float32) * 0.2 + 0.5
        depth = np.zeros((1, self.size, self.size), dtype=np.float32)
        cx, cy = np.random.randint(50, self.size-50, 2)
        y, x = np.ogrid[:self.size, :self.size]
        r = np.sqrt((x - cx)**2 + (y - cy)**2)
        depth[0] = np.clip(1.0 - r / self.size, 0, 1)
        return torch.tensor(img), torch.tensor(depth)
