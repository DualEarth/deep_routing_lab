# src/drl/validation.py

from pathlib import Path

import torch
import torch.nn as nn
from .utils.viz import plot_comparison


def validation_predictions(model, 
                           val_loader, 
                           device,
                           save_dir,
                           clear_existing=True,
                           ):
    """
    Run the model on the validation loader, load each sample's DEM,
    and call plot_comparison(y_true, y_pred, dem, index, save_dir).
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if clear_existing:
        for old_figure in save_dir.glob("comparison_*.png"):
            old_figure.unlink()
    was_training = model.training
    model.eval()

    batch_size = val_loader.batch_size
    dataset = val_loader.dataset

    with torch.no_grad():
        for i, (x, y_true) in enumerate(val_loader):
            x, y_true = x.to(device), y_true.to(device)
            y_pred = model(x)

            for j in range(x.size(0)):
                dataset_index = i * batch_size + j
                sample_name = dataset.samples[dataset_index]
                dem = dataset.denormalize_dem(x[j, 0].cpu().numpy())
                y_true_np = dataset.denormalize_depth(y_true[j].cpu().numpy())
                y_pred_np = dataset.denormalize_depth(y_pred[j].cpu().numpy())

                plot_comparison(
                    y_true_np,
                    y_pred_np,
                    dem,
                    index=sample_name,
                    save_dir=save_dir
                )
    model.train(was_training)

def compute_validation_loss(model, val_loader, device, loss_fn=None):
    """
    Compute average validation loss over the dataset.
    """
    if loss_fn is None:
        loss_fn = nn.MSELoss()

    was_training = model.training
    model.eval()
    val_loss = 0.0
    example_count = 0
    with torch.no_grad():
        for x_val, y_val in val_loader:
            x_val = x_val.to(device)
            y_val = y_val.to(device)

            y_pred_val = model(x_val)
            batch_count = x_val.size(0)
            val_loss += loss_fn(y_pred_val, y_val).item() * batch_count
            example_count += batch_count

    if example_count == 0:
        raise ValueError("validation loader is empty")
    avg_val_loss = val_loss / example_count
    print(f"Validation Loss = {avg_val_loss:.6f}")
    model.train(was_training)
    return avg_val_loss
