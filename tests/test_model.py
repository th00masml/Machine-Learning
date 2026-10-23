import torch

from cvlab.model import SmallResNet


def test_output_shape():
    model = SmallResNet(num_classes=10, width=8)
    assert model(torch.randn(4, 3, 32, 32)).shape == (4, 10)


def test_param_count_default_width():
    n = sum(p.numel() for p in SmallResNet().parameters())
    assert 500_000 < n < 1_000_000
