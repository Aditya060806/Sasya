"""
Train EfficientNet-B4 (timm) on PlantVillage for leaf-disease classification.

PyTorch-native, transfer-learning, mixed-precision. Saves the best-val checkpoint to
models/efficientnet_b4_plantvillage.pth as:
    {model_state_dict, class_names, val_acc, img_size, arch}

Usage:
    python ml/train_efficientnet_b4.py --epochs 3 --img 300 --batch 16

Design notes:
- Dataset: GVJahnavi/PlantVillage_dataset (38 classes, 43.5k train / 10.9k test).
- Schedule: epoch 1 trains the classifier head (backbone frozen) for a fast strong start,
  then remaining epochs fine-tune the whole network at a lower LR.
- Checkpoints the best val-accuracy each epoch, so a usable model exists after epoch 1.
"""

from __future__ import annotations

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(os.path.dirname(HERE), "models")
OUT_PATH = os.path.join(MODELS_DIR, "efficientnet_b4_plantvillage.pth")
DATASET = "GVJahnavi/PlantVillage_dataset"

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class _BatchTransform:
    """Top-level (picklable) transform so DataLoader workers work on Windows spawn."""

    def __init__(self, tf):
        self.tf = tf

    def __call__(self, batch):
        batch["pixel_values"] = [self.tf(im.convert("RGB")) for im in batch["image"]]
        return batch


def _collate(examples):
    x = torch.stack([e["pixel_values"] for e in examples])
    y = torch.tensor([e["label"] for e in examples], dtype=torch.long)
    return x, y


def build_loaders(img: int, batch: int, val_cap: int, workers: int):
    from datasets import load_dataset
    from torchvision import transforms

    train_tf = transforms.Compose([
        transforms.Resize((img, img)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.15, 0.15, 0.15),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img, img)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    ds = load_dataset(DATASET)
    class_names = ds["train"].features["label"].names

    val_split = ds["test"].shuffle(seed=42)
    if val_cap and len(val_split) > val_cap:
        val_split = val_split.select(range(val_cap))

    ds["train"].set_transform(_BatchTransform(train_tf))
    val_split.set_transform(_BatchTransform(eval_tf))

    train_loader = DataLoader(ds["train"], batch_size=batch, shuffle=True, num_workers=workers,
                              collate_fn=_collate, pin_memory=True, drop_last=True,
                              persistent_workers=(workers > 0))
    val_loader = DataLoader(val_split, batch_size=batch, shuffle=False, num_workers=workers,
                            collate_fn=_collate, pin_memory=True,
                            persistent_workers=(workers > 0))
    return train_loader, val_loader, class_names


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(x)
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return correct / max(1, total)


def set_backbone_frozen(model, frozen: bool):
    for name, p in model.named_parameters():
        if "classifier" not in name:      # timm EfficientNet head is `classifier`
            p.requires_grad = not frozen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--img", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--val-cap", type=int, default=2000)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-full", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    set_seed()
    os.makedirs(MODELS_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] device={device} img={args.img} batch={args.batch} epochs={args.epochs}", flush=True)

    print("[data] loading PlantVillage (first run downloads ~cached)...", flush=True)
    train_loader, val_loader, class_names = build_loaders(args.img, args.batch, args.val_cap, args.workers)
    print(f"[data] classes={len(class_names)} train_batches={len(train_loader)} val_batches={len(val_loader)}", flush=True)

    import timm
    model = timm.create_model("efficientnet_b4", pretrained=True, num_classes=len(class_names)).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda")
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        # Epoch 1: freeze backbone (train head). Later: fine-tune full net at low LR.
        if epoch == 1:
            set_backbone_frozen(model, True)
            lr = args.lr_head
        else:
            set_backbone_frozen(model, False)
            lr = args.lr_full
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)

        model.train()
        t0 = time.time()
        running = 0.0
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
            if (i + 1) % 50 == 0:
                avg = running / 50; running = 0.0
                print(f"[e{epoch}] step {i+1}/{len(train_loader)} loss={avg:.3f} "
                      f"({(i+1)*args.batch/(time.time()-t0):.0f} img/s)", flush=True)

        acc = evaluate(model, val_loader, device)
        print(f"[e{epoch}] VAL ACCURACY = {acc:.4f} (time {time.time()-t0:.0f}s)", flush=True)

        if acc > best_acc:
            best_acc = acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "val_acc": round(acc, 4),
                "img_size": args.img,
                "arch": "efficientnet_b4",
            }, OUT_PATH)
            print(f"[e{epoch}] saved best checkpoint -> {OUT_PATH} (val_acc={acc:.4f})", flush=True)

    print(f"[done] best_val_acc={best_acc:.4f} checkpoint={OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
