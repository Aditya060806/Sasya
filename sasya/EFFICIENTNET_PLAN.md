# Sasya — EfficientNet-B4 Disease Model Upgrade Plan

> ✅ COMPLETED. Trained EfficientNet-B4 on full PlantVillage (38 classes) → **99% val accuracy**
> (epoch 2), up from ResNet50's 90%/15 classes. Pluggable backend + Grad-CAM verified live.
> Checkpoint: `models/efficientnet_b4_plantvillage.pth` (~68 MB, git-ignored).


Goal: replace/augment the current ResNet50 leaf-disease classifier (15 classes, ~90%) with
a **PyTorch-native EfficientNet-B4** for higher accuracy and broader crop coverage — done
properly, verifiable, and fail-safe (the app never breaks if the new model is absent).

---

## 1. Decision: train our own (timm), not the Keras HF model

| Option | Verdict |
|--------|---------|
| `liriope/PlantDiseaseDetection` (EfficientNetB4, 97.66%) | ❌ **Keras/TensorFlow** — would add a whole TF runtime, break our clean PyTorch Grad-CAM, and complicate deployment. |
| `Abuzaid01/plant_detector` (EfficientNet-**B2**, PyTorch) | ➖ PyTorch but B2, unknown class list/quality. |
| **Train EfficientNet-B4 via `timm` on PlantVillage (ours)** | ✅ **Chosen** — PyTorch-native, full control of classes, same Grad-CAM path, our own verified weights, no TF. |

Hardware confirmed: **RTX 4050 (CUDA)**, `datasets` installed, ~44 GB free. Feasible with
mixed-precision transfer learning at reduced resolution.

---

## 2. Dataset
- **PlantVillage** via Hugging Face `datasets` (`mohanty/PlantVillage` — 38 classes, 14 crops,
  ~54k leaf images; the field standard for this task).
- Broader than our current 15 (Pepper/Potato/Tomato) → covers Apple, Corn, Grape, etc.,
  which is far more useful for a general Indian-agriculture demo.
- Split: stratified 85/15 train/val (dataset has one split; we split ourselves, seeded).

## 3. Training pipeline (`ml/train_efficientnet_b4.py`)
- Model: `timm.create_model("efficientnet_b4", pretrained=True, num_classes=N)`.
- Input: 320×320 (B4 native is 380; 320 fits 6 GB VRAM comfortably with AMP).
- Transforms: resize/crop, flips, color jitter, ImageNet normalization.
- **Transfer-learning schedule (time-bounded, converges fast on PlantVillage):**
  1. Freeze backbone, train classifier head — 1–2 epochs.
  2. Unfreeze, fine-tune whole net at low LR — 1–2 epochs.
- Mixed precision (`torch.cuda.amp`), AdamW, cosine LR, label smoothing.
- Checkpoint **best val-accuracy** → `models/efficientnet_b4_plantvillage.pth` with
  `{model_state_dict, class_names, val_acc, img_size, arch}`.
- Time control: cap images/epoch if needed; keep best checkpoint; target > current 90%.
- Runs as a **background process**; progress polled. If interrupted, the best checkpoint so far is used.

## 4. Inference backend (`app/disease_cv.py`)
- Introduce a **pluggable backend** selected by env `DISEASE_MODEL`:
  - `resnet50` (default, existing crop_disease_v3) — always works, zero risk.
  - `efficientnet_b4` — loads the new checkpoint via timm if present.
- Auto-detect: if `efficientnet_b4` checkpoint exists and timm importable → prefer it;
  else fall back to resnet50; else mock. `is_available()` stays truthful.
- Unified `predict()` output schema unchanged (so `/scan` and the UI need no changes).

## 5. Grad-CAM for EfficientNet-B4
- Target layer for timm EfficientNet: `model.conv_head` (final conv before pooling) or
  `model.blocks[-1]`. Same hook-based CAM code, generalized to accept a target module.
- Verify heatmap renders for the B4 backbone.

## 6. API / UI
- No schema changes. `/scan/status` and `/model_info` report the active backbone + accuracy.
- Add `GET /model/info` (or extend health) to show which disease model is live.

## 7. Tests
- Backend selection logic (env var → chosen backend), fail-safe fallback.
- Grad-CAM target-layer resolution for both backbones (pure/shape tests).
- Existing disease mapping + scan tests remain green.
- Do NOT load the 100 MB/large models in unit tests (keep CI fast); verify inference live.

## 8. Verification / Definition of done
- `train_efficientnet_b4.py` runs on GPU, reports val accuracy **> 0.90** (target 95%+),
  saves checkpoint + class list.
- `DISEASE_MODEL=efficientnet_b4` → `/scan` returns predictions **and** a Grad-CAM heatmap.
- ResNet50 fallback verified (unset/rename checkpoint → still works).
- Full pytest suite green. No regressions. Every path fail-safe.

## 9. Risks & mitigations
| Risk | Mitigation |
|------|-----------|
| Dataset download large/slow | Use HF cache; verify a tiny slice first; ~2 GB fits disk. |
| 6 GB VRAM OOM at 380px | Train at 320px, batch 16, AMP; reduce batch on OOM. |
| Training time in one session | Time-bounded schedule + best-checkpoint; background process + polling. |
| New model underperforms | Keep ResNet50 as default; only switch after val-acc beats 90%. |
| timm/version issues | Pin compatible timm; fail-safe import guards. |

## 10. Sequence
1. Install `timm`. 2. Verify dataset slice loads. 3. Write training script + backend + Grad-CAM
generalization. 4. Start training (background), poll. 5. Integrate best checkpoint, set default.
6. Live-verify `/scan` + heatmap. 7. Run tests. 8. Update docs.
