import torch

from speech_interpretability.sae.model import SparseAutoencoder, sae_loss


def test_sae_forward_shapes_and_loss():
    model = SparseAutoencoder(input_dim=16, expansion_factor=4)
    x = torch.randn(5, 16)
    x_hat, z = model(x)
    loss = sae_loss(x, x_hat, z, sparsity_coefficient=1e-3)
    assert x_hat.shape == x.shape
    assert z.shape == (5, 64)
    assert loss.total.ndim == 0
