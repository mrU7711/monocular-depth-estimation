"""Training pipeline."""

import torch
import yaml
from src.model import DepthEstimationModel
from src.losses import ScaleInvariantLoss
from src.dataset import SyntheticDepthDataset
from torch.utils.data import DataLoader

def train(config_path="config/config.yaml"):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DepthEstimationModel(pretrained=config["model"]["pretrained"]).to(device)
    dataset = SyntheticDepthDataset(n=100, size=config["data"]["image_size"])
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=True)
    criterion = ScaleInvariantLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    print(f"Training depth model on {device}")
    for epoch in range(min(config["training"]["epochs"], 5)):
        total_loss = 0
        for imgs, depths in loader:
            imgs, depths = imgs.to(device), depths.to(device)
            optimizer.zero_grad()
            pred = model(imgs)
            loss = criterion(pred, depths)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1} loss: {total_loss/len(loader):.4f}")

if __name__ == "__main__":
    train()
