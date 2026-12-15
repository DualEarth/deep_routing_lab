import numpy as np
from config import num_images, image_size, batch_size, num_images_train
import torch
from torch.utils.data import DataLoader, TensorDataset


# ──────────────────────────────────────────────────────────────────────
# FUNCTION TO DEFINE THE SYSTEM PROCESS CONNECTING OUTPUT WITH X1 AND X2
# ──────────────────────────────────────────────────────────────────────
def SYSTEM_PROCESS(x1, x2):
    """
    Combine input tensors x1 and x2 into the output y.
    Currently performs element-wise product: y = x1 * x2

    Args:
        x1 (np.ndarray): Input array of shape (N, H, W)
        x2 (np.ndarray): Input array of shape (N, H, W)

    Returns:
        y (np.ndarray): Output array of shape (N, H, W)
    """
    return x1 * x2  # Can be replaced with any other operation
# ──────────────────────────────────────────────────────────────────────

def generate_synthetic_data(seed: int = 42):
    """Generate a reproducible toy reduction: two fields map to their product."""
    rng = np.random.default_rng(seed)
    shape = (num_images, 1, 1)
    x_angle = np.deg2rad(np.arange(image_size, dtype=np.float32))[None, :, None]
    y_angle = np.deg2rad(np.arange(image_size, dtype=np.float32))[None, None, :]

    multiplier1 = rng.uniform(0.8, 1.2, size=shape)
    addition1 = rng.uniform(-0.1, 0.1, size=shape)
    rotation1 = np.deg2rad(rng.uniform(10, 80, size=shape))
    x1_profile = multiplier1 * np.sin(rotation1 + x_angle) + addition1
    X1 = np.broadcast_to(x1_profile, (num_images, image_size, image_size)).copy()

    multiplier2 = rng.uniform(0.8, 1.2, size=shape)
    addition2 = rng.uniform(-0.1, 0.1, size=shape)
    rotation2 = np.deg2rad(rng.uniform(10, 80, size=shape))
    x2_profile = multiplier2 * np.cos(rotation2 + y_angle) + addition2
    X2 = np.broadcast_to(x2_profile, (num_images, image_size, image_size)).copy()

    y = SYSTEM_PROCESS(X1, X2).astype(np.float32, copy=False)
    X1 = X1.astype(np.float32, copy=False)
    X2 = X2.astype(np.float32, copy=False)
    
    # Convert data to PyTorch tensors
    X1 = torch.from_numpy(X1).unsqueeze(1)  # Add channel dimension
    X2 = torch.from_numpy(X2).unsqueeze(1)  # Add channel dimension
    y = torch.from_numpy(y).unsqueeze(1)    # Add channel dimension
    
    # Split into training and evaluation datasets
    X1_train = X1[:num_images_train]
    X2_train = X2[:num_images_train]
    y_train = y[:num_images_train]
    
    X1_eval = X1[num_images_train:]
    X2_eval = X2[num_images_train:]
    y_eval = y[num_images_train:]
    
    # Create datasets and dataloaders
    train_dataset = TensorDataset(X1_train, X2_train, y_train)
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    eval_dataset = TensorDataset(X1_eval, X2_eval, y_eval)
    eval_dataloader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)
    
    return train_dataset, train_dataloader, eval_dataset, eval_dataloader
