import argparse
from pathlib import Path

import torch

from cvlab.data import cifar10_loaders
from cvlab.engine import evaluate, train_one_epoch
from cvlab.model import SmallResNet


def parse_args():
    p = argparse.ArgumentParser(description="Train SmallResNet on CIFAR-10")
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default="checkpoints/smallresnet.pt")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, test_loader = cifar10_loaders(args.data, args.batch_size, args.workers)

    model = SmallResNet(width=args.width).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader))

    best_acc = 0.0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device, scheduler)
        test_loss, test_acc = evaluate(model, test_loader, device)
        print(f"epoch {epoch:3d}  train loss {train_loss:.3f} acc {train_acc:.3f}  "
              f"test loss {test_loss:.3f} acc {test_acc:.3f}")
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({"model": model.state_dict(), "width": args.width, "acc": test_acc}, out)
    print(f"best test acc {best_acc:.3f}, saved to {out}")


if __name__ == "__main__":
    main()
