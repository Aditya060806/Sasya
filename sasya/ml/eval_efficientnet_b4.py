"""
Evaluate the trained EfficientNet-B4 checkpoint on the PlantVillage held-out test
split and report honest metrics: overall accuracy, macro/weighted F1, per-class
precision/recall/F1, and per-crop F1. Prints a JSON block for the README.

Usage:
    python ml/eval_efficientnet_b4.py --cap 0   # 0 = full test set
"""
from __future__ import annotations
import argparse, json, os, time
import torch, torch.nn as nn
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(os.path.dirname(HERE), "models", "efficientnet_b4_plantvillage.pth")
DATASET = "GVJahnavi/PlantVillage_dataset"
MEAN = [0.485, 0.456, 0.406]; STD = [0.229, 0.224, 0.225]


class _T:
    def __init__(self, tf): self.tf = tf
    def __call__(self, b): b["pixel_values"] = [self.tf(im.convert("RGB")) for im in b["image"]]; return b


def _collate(ex):
    x = torch.stack([e["pixel_values"] for e in ex])
    y = torch.tensor([e["label"] for e in ex], dtype=torch.long)
    return x, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=0)       # 0 => full test split
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    class_names = ck["class_names"]; img = ck.get("img_size", 300)
    print(f"[setup] device={device} classes={len(class_names)} img={img} ckpt_val_acc={ck.get('val_acc')}", flush=True)

    import timm
    from datasets import load_dataset
    from torchvision import transforms
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score

    model = timm.create_model(ck.get("arch", "efficientnet_b4"), pretrained=False, num_classes=len(class_names))
    model.load_state_dict(ck["model_state_dict"]); model.to(device).eval()

    eval_tf = transforms.Compose([transforms.Resize((img, img)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    ds = load_dataset(DATASET)
    test = ds["test"].shuffle(seed=42)
    if args.cap and len(test) > args.cap:
        test = test.select(range(args.cap))
    test.set_transform(_T(eval_tf))
    loader = DataLoader(test, batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=_collate, pin_memory=True)

    preds, gts = [], []
    t0 = time.time()
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(x)
            preds.extend(out.argmax(1).cpu().tolist()); gts.extend(y.tolist())
            if (i + 1) % 20 == 0:
                print(f"[eval] {len(gts)}/{len(test)} ({len(gts)/(time.time()-t0):.0f} img/s)", flush=True)

    acc = accuracy_score(gts, preds)
    p, r, f1, sup = precision_recall_fscore_support(gts, preds, labels=list(range(len(class_names))), zero_division=0)
    mp, mr, mf1, _ = precision_recall_fscore_support(gts, preds, average="macro", zero_division=0)
    wp, wr, wf1, _ = precision_recall_fscore_support(gts, preds, average="weighted", zero_division=0)

    # per-crop aggregation (crop = text before "___")
    crops = {}
    for idx, name in enumerate(class_names):
        crop = name.split("___")[0].replace("_", " ").strip()
        c = crops.setdefault(crop, {"tp_f1_sum": 0.0, "sup": 0, "correct": 0, "n": 0})
        c["sup"] += int(sup[idx])
    # per-crop accuracy from raw preds
    for gt, pr in zip(gts, preds):
        crop = class_names[gt].split("___")[0].replace("_", " ").strip()
        c = crops[crop]; c["n"] += 1; c["correct"] += int(gt == pr)
    per_crop = {k: {"acc": round(v["correct"] / max(1, v["n"]), 4), "n": v["n"]} for k, v in crops.items() if v["n"] > 0}

    per_class = sorted(
        [{"class": class_names[i], "f1": round(float(f1[i]), 4), "precision": round(float(p[i]), 4),
          "recall": round(float(r[i]), 4), "support": int(sup[i])} for i in range(len(class_names))],
        key=lambda d: d["f1"])

    summary = {
        "n_images": len(gts), "n_classes": len(class_names),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(mf1), 4), "macro_precision": round(float(mp), 4), "macro_recall": round(float(mr), 4),
        "weighted_f1": round(float(wf1), 4),
        "classes_with_f1_ge_0.99": sum(1 for x in f1 if x >= 0.99),
        "classes_with_f1_ge_0.95": sum(1 for x in f1 if x >= 0.95),
        "weakest_classes": per_class[:5],
        "per_crop": per_crop,
        "eval_seconds": round(time.time() - t0, 1),
    }
    print("=== SUMMARY_JSON_START ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=== SUMMARY_JSON_END ===", flush=True)


if __name__ == "__main__":
    main()
