# Machine-Learning

Computer vision starter: a small ResNet trained on CIFAR-10 with PyTorch.

```
pip install -r requirements.txt
python train.py --epochs 20          # downloads CIFAR-10 into data/, saves checkpoints/smallresnet.pt
python predict.py path/to/image.jpg  # top-3 classes
pytest
```

Layout:

- `cvlab/data.py`: CIFAR-10 loaders, augmentation (random crop + flip), normalization
- `cvlab/model.py`: `SmallResNet`, four residual blocks, about 0.6M params at `--width 32`
- `cvlab/engine.py`: `train_one_epoch` and `evaluate`
- `train.py`: SGD with Nesterov momentum and a OneCycle LR schedule, keeps the best checkpoint by test accuracy
- `predict.py`: classifies a single image from a checkpoint

On one GPU, 20 epochs should land somewhere around 90% test accuracy. That number is an estimate, not a measured result from this repo.
