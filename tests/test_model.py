import torch

from drl.deep_router import DeepRoutingUNet


def test_unet_preserves_native_grid_shape_and_nonnegative_depth():
    model = DeepRoutingUNet(in_channels=6, base_channels=4)
    prediction = model(torch.randn(2, 6, 54, 54))
    assert prediction.shape == (2, 1, 54, 54)
    assert torch.all(prediction >= 0.0)
