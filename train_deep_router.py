#train_deep_router.py

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from drl.deep_dataset import DeepRoutingDataset
from drl.deep_router import DeepRoutingUNet
from drl.validation import compute_validation_loss
from drl.utils.config_loader import load_config

def train_deep_model(config_path='config/config.yaml'):
    cfg = load_config(config_path)
    dataset_cfg = cfg['dataset']
    train_cfg = cfg['training']

    seed = int(train_cfg.get('split_seed', 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device(train_cfg['device'])

    # Dataset and DataLoader
    train_dataset = DeepRoutingDataset(cfg, split='train')
    val_dataset = DeepRoutingDataset(cfg, split='val')
    if len(train_dataset) == 0 or len(val_dataset) == 0:
        raise ValueError("training and validation splits must both contain samples")

    # Loaders
    train_loader = DataLoader(train_dataset, batch_size=train_cfg['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=train_cfg['batch_size'], shuffle=False)

    # Model
    in_channels = 1 + dataset_cfg['rain_snapshots']
    model = DeepRoutingUNet(
        in_channels=in_channels,
        out_channels=1,
        base_channels=train_cfg.get('base_channels', 16),
    )
    model = model.to(device)

    # # Optimizer and Loss
    optimizer = optim.Adam(model.parameters(), lr=float(train_cfg['learning_rate']))
    loss_fn = nn.MSELoss()

    # Training loop
    model.train()
    best_val_loss = float('inf')
    for epoch in range(train_cfg['epochs']):
        epoch_loss = 0.0
        example_count = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{train_cfg['epochs']}")

        for x, y in pbar:
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            y_pred = model(x)

            loss = loss_fn(y_pred, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * x.size(0)
            example_count += x.size(0)
            pbar.set_postfix({'loss': loss.item()})

        print(f"Epoch {epoch+1}: Avg Loss = {epoch_loss / example_count:.6f}")

        avg_val_loss = compute_validation_loss(model, val_loader, device)
        print(f"Validation Loss = {avg_val_loss:.6f}")
        
        model.train()
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs(train_cfg['model_dir'], exist_ok=True)
            model_path = os.path.join(train_cfg['model_dir'], 'deep_routing_model.pth')
            torch.save(model.state_dict(), model_path)

    return model, val_loader, device

if __name__ == "__main__":
    print("training deep router")
    model, val_loader, device = train_deep_model()
    print("deep router now trained")
