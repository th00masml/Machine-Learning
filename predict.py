import argparse

import torch
from PIL import Image

from cvlab.data import CIFAR10_CLASSES, eval_transform
from cvlab.model import SmallResNet


def main():
    p = argparse.ArgumentParser(description="Classify an image with a trained SmallResNet")
    p.add_argument("image")
    p.add_argument("--checkpoint", default="checkpoints/smallresnet.pt")
    p.add_argument("--top", type=int, default=3)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model = SmallResNet(width=ckpt["width"])
    model.load_state_dict(ckpt["model"])
    model.eval()

    x = eval_transform()(Image.open(args.image).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = model(x).softmax(1)[0]
    for p_, idx in zip(*probs.topk(args.top)):
        print(f"{CIFAR10_CLASSES[idx]:>10s}  {p_.item():.3f}")


if __name__ == "__main__":
    main()
