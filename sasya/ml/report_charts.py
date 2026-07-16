"""
Generate real, reproducible evaluation charts for the trained EfficientNet-B4
leaf-disease model, from a full pass over the PlantVillage held-out test split.

Outputs (dark, on-brand PNGs) to <repo>/assets/metrics/:
    confusion_matrix.png   - 38x38 row-normalised (recall) confusion heatmap
    per_class_f1.png       - F1 for all 38 classes, sorted
    per_crop_accuracy.png  - accuracy per crop (14 crops)
    confidence_hist.png    - top-1 confidence, correct vs incorrect
    metrics.json           - the underlying numbers

No synthetic data: every value comes from the model's own predictions.

Usage:  python ml/report_charts.py
"""
from __future__ import annotations
import json, os, time
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
SASYA = os.path.dirname(HERE)
REPO = os.path.dirname(SASYA)
CKPT = os.path.join(SASYA, "models", "efficientnet_b4_plantvillage.pth")
OUT = os.path.join(REPO, "assets", "metrics")
DATASET = "GVJahnavi/PlantVillage_dataset"
MEAN = [0.485, 0.456, 0.406]; STD = [0.229, 0.224, 0.225]

# on-brand palette
BG = "#0a0a0c"; FG = "#e8ece9"; MUT = "#8b938d"; GRID = "#23272400"
GREEN = "#33c27f"; WARN = "#f0a83a"; BAD = "#e5573f"


class _T:
    def __init__(self, tf): self.tf = tf
    def __call__(self, b): b["pixel_values"] = [self.tf(im.convert("RGB")) for im in b["image"]]; return b


def _collate(ex):
    return torch.stack([e["pixel_values"] for e in ex]), torch.tensor([e["label"] for e in ex], dtype=torch.long)


def crop_of(name: str) -> str:
    return name.split("__")[0].replace("_", " ").strip()


def short(name: str) -> str:
    parts = name.split("__")
    crop = parts[0].replace("_", " ").strip()
    dis = parts[-1].replace("_", " ").strip() if len(parts) > 1 else "healthy"
    dis = dis.lstrip("_").strip()
    return f"{crop[:10]} · {dis[:16]}"


def run_inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    class_names = ck["class_names"]; img = ck.get("img_size", 300)
    import timm
    from datasets import load_dataset
    from torchvision import transforms
    model = timm.create_model(ck.get("arch", "efficientnet_b4"), pretrained=False, num_classes=len(class_names))
    model.load_state_dict(ck["model_state_dict"]); model.to(device).eval()
    tf = transforms.Compose([transforms.Resize((img, img)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    ds = load_dataset(DATASET)["test"].shuffle(seed=42)
    ds.set_transform(_T(tf))
    loader = DataLoader(ds, batch_size=48, shuffle=False, num_workers=4, collate_fn=_collate, pin_memory=True)
    preds, gts, confs = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                out = model(x)
            prob = out.float().softmax(1)
            c, p = prob.max(1)
            preds.extend(p.cpu().tolist()); gts.extend(y.tolist()); confs.extend(c.cpu().tolist())
            if (i + 1) % 20 == 0:
                print(f"  {len(gts)}/{len(ds)} ({len(gts)/(time.time()-t0):.0f} img/s)", flush=True)
    print(f"[eval] {len(gts)} images in {time.time()-t0:.0f}s", flush=True)
    return np.array(gts), np.array(preds), np.array(confs), class_names


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "text.color": FG, "axes.labelcolor": MUT, "xtick.color": MUT, "ytick.color": MUT,
        "axes.edgecolor": "#2b302d", "font.size": 9, "font.family": "DejaVu Sans",
        "axes.titlecolor": FG, "figure.dpi": 150,
    })
    return plt


def green_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("sasya", ["#0a0a0c", "#123020", "#1f7a46", GREEN, "#9bf0c2"])


def main():
    os.makedirs(OUT, exist_ok=True)
    gts, preds, confs, class_names = run_inference()
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, accuracy_score
    plt = style(); cmap = green_cmap()
    n = len(class_names)
    labels = list(range(n))
    p, r, f1, sup = precision_recall_fscore_support(gts, preds, labels=labels, zero_division=0)
    acc = accuracy_score(gts, preds)
    mp, mr, mf1, _ = precision_recall_fscore_support(gts, preds, average="macro", zero_division=0)
    _, _, wf1, _ = precision_recall_fscore_support(gts, preds, average="weighted", zero_division=0)

    # 1) confusion matrix (row-normalised = recall on the diagonal)
    cm = confusion_matrix(gts, preds, labels=labels).astype(float)
    cmn = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    short_labels = [short(c) for c in class_names]
    fig, ax = plt.subplots(figsize=(13.5, 12))
    im = ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(short_labels, rotation=90, fontsize=5.5)
    ax.set_yticklabels(short_labels, fontsize=5.5)
    ax.set_title("Confusion matrix — EfficientNet-B4 on PlantVillage test (row-normalised)", fontsize=12, pad=14)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    cb = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.02); cb.ax.tick_params(labelsize=8)
    cb.set_label("Fraction of true class", color=MUT, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "confusion_matrix.png"), bbox_inches="tight"); plt.close(fig)

    # 2) per-class F1, sorted
    order = np.argsort(f1)
    from matplotlib import cm as mcm
    colors = cmap(0.25 + 0.7 * f1[order])
    fig, ax = plt.subplots(figsize=(9, 12))
    ax.barh(range(n), f1[order], color=colors, edgecolor="none")
    ax.set_yticks(range(n)); ax.set_yticklabels([short_labels[i] for i in order], fontsize=6.5)
    ax.set_xlim(0.8, 1.0); ax.set_xlabel("F1 score")
    ax.set_title("Per-class F1 across 38 classes (sorted)", fontsize=12, pad=12)
    ax.grid(axis="x", color="#242926", linewidth=0.6)
    for i, v in enumerate(f1[order]):
        ax.text(min(v + 0.003, 0.998), i, f"{v:.2f}", va="center", fontsize=6, color=MUT)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "per_class_f1.png"), bbox_inches="tight"); plt.close(fig)

    # 3) per-crop accuracy
    crops = {}
    for g, pr in zip(gts, preds):
        c = crop_of(class_names[g]); d = crops.setdefault(c, [0, 0]); d[1] += 1; d[0] += int(g == pr)
    citems = sorted(crops.items(), key=lambda kv: kv[1][0] / kv[1][1])
    cnames = [k for k, _ in citems]; caccs = [v[0] / v[1] for _, v in citems]; cn_sup = [v[1] for _, v in citems]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(range(len(cnames)), caccs, color=cmap(0.3 + 0.65 * np.array(caccs)), edgecolor="none")
    ax.set_yticks(range(len(cnames))); ax.set_yticklabels(cnames, fontsize=9)
    ax.set_xlim(0.9, 1.0); ax.set_xlabel("Accuracy")
    ax.set_title("Per-crop accuracy (14 crops)", fontsize=12, pad=12)
    ax.grid(axis="x", color="#242926", linewidth=0.6)
    for i, (v, s) in enumerate(zip(caccs, cn_sup)):
        ax.text(min(v + 0.001, 0.999), i, f"{v*100:.1f}%  (n={s})", va="center", fontsize=7.5, color=MUT)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "per_crop_accuracy.png"), bbox_inches="tight"); plt.close(fig)

    # 4) confidence histogram, correct vs incorrect
    correct = confs[gts == preds]; wrong = confs[gts != preds]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bins = np.linspace(0, 1, 26)
    ax.hist(correct, bins=bins, color=GREEN, alpha=0.85, label=f"correct (n={len(correct)})")
    ax.hist(wrong, bins=bins, color=BAD, alpha=0.85, label=f"incorrect (n={len(wrong)})")
    ax.set_yscale("log"); ax.set_xlabel("Top-1 softmax confidence"); ax.set_ylabel("Images (log)")
    ax.set_title("Prediction confidence — correct vs incorrect", fontsize=12, pad=12)
    ax.grid(axis="y", color="#242926", linewidth=0.6)
    leg = ax.legend(facecolor=BG, edgecolor="#2b302d", labelcolor=FG, fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "confidence_hist.png"), bbox_inches="tight"); plt.close(fig)

    metrics = {
        "n_images": int(len(gts)), "n_classes": n,
        "accuracy": round(float(acc), 4), "macro_f1": round(float(mf1), 4),
        "macro_precision": round(float(mp), 4), "macro_recall": round(float(mr), 4),
        "weighted_f1": round(float(wf1), 4),
        "mean_confidence_correct": round(float(correct.mean()), 4),
        "mean_confidence_incorrect": round(float(wrong.mean()), 4) if len(wrong) else None,
        "per_crop_accuracy": {k: round(v[0] / v[1], 4) for k, v in crops.items()},
    }
    with open(os.path.join(OUT, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("[done] charts + metrics.json ->", OUT, flush=True)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
