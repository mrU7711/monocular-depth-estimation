"""Depth map visualization."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

def plot_depth(image, depth_pred, depth_gt=None, save_path=None):
    n = 3 if depth_gt is not None else 2
    fig, axes = plt.subplots(1, n, figsize=(5*n, 5))
    axes[0].imshow(image.permute(1,2,0).clip(0,1))
    axes[0].set_title("Input")
    axes[1].imshow(depth_pred.squeeze(), cmap="magma")
    axes[1].set_title("Predicted Depth")
    if depth_gt is not None:
        axes[2].imshow(depth_gt.squeeze(), cmap="magma")
        axes[2].set_title("Ground Truth")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
    plt.close()
