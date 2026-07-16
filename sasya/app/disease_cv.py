"""
Leaf disease detection for Track 1 (image path) with a pluggable model backend.

Backends (selected by env DISEASE_MODEL, else auto-detected):
  - "efficientnet_b4" : timm EfficientNet-B4 trained on PlantVillage (38 classes) — preferred
                        when models/efficientnet_b4_plantvillage.pth exists.
  - "resnet50"        : original crop_disease_v3 ResNet50 (15 classes) — always-available fallback.

Everything is fail-safe and lazy: if torch / a checkpoint is missing, is_available() returns
False and the API reports the feature as disabled instead of crashing. Detected diseases map
to the recommender's problem taxonomy so a scan can drive Track 2. Output schema is stable
across backends, and Grad-CAM works for both.
"""

from __future__ import annotations

import io
import os
from functools import lru_cache
from typing import Any, Dict, List, Optional

_ROOT = os.path.dirname(os.path.dirname(__file__))

# --- Checkpoint locations -------------------------------------------------
_RESNET_CANDIDATES = [
    os.path.join(_ROOT, "models", "crop_disease_v3_model.pth"),
]
_EFFB4_CANDIDATES = [
    os.path.join(_ROOT, "models", "efficientnet_b4_plantvillage.pth"),
]

_RESNET_DEFAULT_CLASSES = [
    "Pepper__bell___Bacterial_spot", "Pepper__bell___healthy",
    "Potato___Early_blight", "Potato___healthy", "Potato___Late_blight",
    "Tomato__Target_Spot", "Tomato__Tomato_mosaic_virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus", "Tomato_Bacterial_spot",
    "Tomato_Early_blight", "Tomato_healthy", "Tomato_Late_blight",
    "Tomato_Leaf_Mold", "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
]

# Disease keyword -> recommender problem taxonomy flag (covers 38-class PlantVillage).
_DISEASE_TO_PROBLEM = {
    "blight": "fungal_blight",
    "target_spot": "fungal_blight",
    "septoria": "fungal_blight",
    "leaf_spot": "fungal_blight",
    "gray_leaf_spot": "fungal_blight",
    "cercospora": "fungal_blight",
    "scab": "fungal_blight",
    "rust": "fungal_blight",
    "black_rot": "fungal_blight",
    "esca": "fungal_blight",
    "black_measles": "fungal_blight",
    "powdery_mildew": "leaf_mold",
    "leaf_mold": "leaf_mold",
    "mold": "leaf_mold",
    "leaf_scorch": "fungal_blight",
    "bacterial_spot": "bacterial_spot",
    "spider_mites": "insect_pest",
    "spider_mite": "insect_pest",
    "mosaic_virus": "insect_pest",
    "yellow_leaf_curl": "insect_pest",
    "yellowleaf": "insect_pest",
    "curl_virus": "insect_pest",
    "greening": "insect_pest",       # citrus greening (psyllid-vectored)
    "haunglongbing": "insect_pest",
}

# Normalize CV crop tokens to the biological-product catalog's crop vocabulary.
_CROP_NORMALIZE = {
    "corn": "maize", "grape": "grapes", "pepper": "pepper", "pepper,": "pepper",
    "soybean": "soybean", "bell": "pepper",
}


def _find_first(paths: List[str]) -> Optional[str]:
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def _torch_ok() -> bool:
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        from PIL import Image  # noqa: F401
        return True
    except Exception:
        return False


def active_backend() -> Optional[str]:
    """Decide which backend to use: explicit env override, else best available."""
    forced = os.environ.get("DISEASE_MODEL", "").lower().strip()
    effb4 = _find_first(_EFFB4_CANDIDATES)
    resnet = _find_first(_RESNET_CANDIDATES)

    if forced == "efficientnet_b4":
        return "efficientnet_b4" if effb4 else None
    if forced == "resnet50":
        return "resnet50" if resnet else None

    # Auto: prefer EfficientNet-B4 if trained + timm present, else ResNet50.
    if effb4:
        try:
            import timm  # noqa: F401
            return "efficientnet_b4"
        except Exception:
            pass
    if resnet:
        return "resnet50"
    return None


def is_available() -> bool:
    return _torch_ok() and active_backend() is not None


# --------------------------------------------------------------------------
# Model loading (cached)
# --------------------------------------------------------------------------
def _build_resnet50(num_classes: int):
    import torch.nn as nn
    import torchvision.models as models

    resnet = models.resnet50(weights=None)
    n = resnet.fc.in_features
    resnet.fc = nn.Sequential(
        nn.Dropout(0.5), nn.Linear(n, 1024), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
        nn.Dropout(0.3), nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
        nn.Dropout(0.2), nn.Linear(512, num_classes),
    )
    return resnet


@lru_cache(maxsize=2)
def _load(backend: str):
    """Load a backend once. Returns dict(model, classes, device, arch, img_size, target_layer)."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _safe_load(p):
        # Prefer weights_only=True (no arbitrary code execution on unpickle); fall back
        # for older torch or checkpoints with non-allowlisted globals.
        try:
            return torch.load(p, map_location=device, weights_only=True)
        except Exception:
            return torch.load(p, map_location=device, weights_only=False)

    if backend == "efficientnet_b4":
        import timm
        path = _find_first(_EFFB4_CANDIDATES)
        ckpt = _safe_load(path)
        classes = ckpt.get("class_names", [])
        img_size = int(ckpt.get("img_size", 256))
        model = timm.create_model("efficientnet_b4", pretrained=False, num_classes=len(classes))
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.to(device).eval()
        return {"model": model, "classes": classes, "device": device,
                "arch": "efficientnet_b4", "img_size": img_size,
                "target_layer": model.conv_head, "val_acc": ckpt.get("val_acc")}

    # resnet50
    path = _find_first(_RESNET_CANDIDATES)
    ckpt = _safe_load(path)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        classes = ckpt.get("class_names", _RESNET_DEFAULT_CLASSES)
    else:
        state, classes = ckpt, _RESNET_DEFAULT_CLASSES
    cleaned = {(k[len("resnet."):] if k.startswith("resnet.") else k): v for k, v in state.items()}
    model = _build_resnet50(len(classes))
    model.load_state_dict(cleaned, strict=True)
    model.to(device).eval()
    return {"model": model, "classes": classes, "device": device,
            "arch": "resnet50", "img_size": 224, "target_layer": model.layer4, "val_acc": None}


def model_info() -> Dict[str, Any]:
    backend = active_backend()
    if not backend or not _torch_ok():
        return {"available": False, "backend": None}
    try:
        m = _load(backend)
        return {"available": True, "backend": m["arch"], "num_classes": len(m["classes"]),
                "img_size": m["img_size"], "val_acc": m["val_acc"], "device": str(m["device"])}
    except Exception as exc:
        return {"available": False, "backend": backend, "error": str(exc)}


# --------------------------------------------------------------------------
# Class parsing + taxonomy mapping
# --------------------------------------------------------------------------
def _parse_class(label: str) -> Dict[str, str]:
    for sep in ("___", "__", "_"):
        if sep in label:
            crop, disease = label.split(sep, 1)
            crop = crop.split("__")[0].split("_")[0].strip().strip(",")
            return {"crop": crop, "disease": disease}
    return {"crop": "Unknown", "disease": label}


def normalize_crop(crop: str) -> str:
    return _CROP_NORMALIZE.get(crop.lower().strip(), crop.lower().strip())


def map_to_problems(label: str) -> List[str]:
    low = label.lower()
    if "healthy" in low:
        return []
    problems = []
    for key, prob in _DISEASE_TO_PROBLEM.items():
        if key in low:
            problems.append(prob)
    return list(dict.fromkeys(problems))


# --------------------------------------------------------------------------
# Grad-CAM
# --------------------------------------------------------------------------
def _jet_colormap(v):
    import numpy as np
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0, 1)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0, 1)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype("uint8")


def _gradcam(model, x, class_idx, target_layer, out_size):
    import torch
    import torch.nn.functional as F

    store = {}

    def fwd_hook(_m, _inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)
        logits[0, class_idx].backward()
        acts, grads = store["act"], store["grad"]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=(out_size, out_size), mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.detach().cpu().numpy()
    finally:
        handle.remove()


def _overlay_heatmap(pil_image, cam, size) -> str:
    import base64
    import numpy as np
    from PIL import Image

    orig = np.array(pil_image.resize((size, size)).convert("RGB")).astype(float)
    heat = _jet_colormap(cam).astype(float)
    blend = np.clip(0.55 * orig + 0.45 * heat, 0, 255).astype("uint8")
    buf = io.BytesIO()
    Image.fromarray(blend).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------
def predict(image_bytes: bytes, explain: bool = True) -> Dict[str, Any]:
    """Classify a leaf image. Returns disease, crop, confidence, mapped problems, backend,
    and (optionally) a Grad-CAM heatmap."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms

    backend = active_backend()
    m = _load(backend)
    model, classes, device = m["model"], m["classes"], m["device"]
    size = m["img_size"]

    # Guard against decompression bombs: header read is cheap; reject huge canvases
    # before decoding pixels (which is what would exhaust memory).
    image = Image.open(io.BytesIO(image_bytes))
    w, h = image.size
    if w * h > 40_000_000:  # ~40 megapixels
        raise ValueError("image resolution too large")
    image = image.convert("RGB")
    tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    x = tfm(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)[0]
        idx = int(torch.argmax(probs).item())
        confidence = float(probs[idx].item())

    label = classes[idx]
    parsed = _parse_class(label)
    top3 = sorted(
        [{"class": classes[i], "prob": round(float(probs[i].item()), 4)} for i in range(len(classes))],
        key=lambda d: d["prob"], reverse=True,
    )[:3]

    result = {
        "available": True,
        "backend": m["arch"],
        "predicted_class": label,
        "crop": parsed["crop"],
        "crop_normalized": normalize_crop(parsed["crop"]),
        "disease": parsed["disease"].replace("_", " ").strip(),
        "confidence": round(confidence, 4),
        "is_healthy": "healthy" in label.lower(),
        "detected_problems": map_to_problems(label),
        "top_predictions": top3,
    }

    if explain:
        try:
            x_grad = tfm(image).unsqueeze(0).to(device).requires_grad_(True)
            cam = _gradcam(model, x_grad, idx, m["target_layer"], size)
            result["heatmap_base64"] = _overlay_heatmap(image, cam, size)
            result["explanation_method"] = "Grad-CAM"
        except Exception as exc:
            result["heatmap_error"] = str(exc)

    return result
