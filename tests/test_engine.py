import torch
from torch.utils.data import DataLoader, TensorDataset

from cvlab.engine import evaluate, train_one_epoch
from cvlab.model import SmallResNet


def test_overfits_tiny_batch():
    torch.manual_seed(0)
    images = torch.randn(16, 3, 32, 32)
    labels = torch.randint(0, 10, (16,))
    loader = DataLoader(TensorDataset(images, labels), batch_size=16)
    model = SmallResNet(width=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)

    for _ in range(60):
        train_one_epoch(model, loader, optimizer, "cpu")
    _, acc = evaluate(model, loader, "cpu")
    assert acc == 1.0
