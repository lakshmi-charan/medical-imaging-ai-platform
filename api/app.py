from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Tuple

import torch
from fastapi import FastAPI, UploadFile, File
from PIL import Image
from torchvision import transforms

from src.models import build_resnet50

APP_TITLE = "Medical Imaging Multi-Task Inference API"

TASK_TO_MODEL: Dict[str, Path] = {
    "xray_pneumonia": Path("artifacts") / "best_model.pt",  # fallback
    "mri_brain_tumor": Path("artifacts") / "best_model_mri_brain_tumor.pt",
}

# If you later rename xray model to best_model_xray_pneumonia.pt, just update map above.

app = FastAPI(title=APP_TITLE)

device = "cuda" if torch.cuda.is_available() else "cpu"

# cache models per task
_model_cache: Dict[str, Tuple[torch.nn.Module, Dict[int, str]]] = {}


def build_eval_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def load_task_model(task: str):
    if task in _model_cache:
        return _model_cache[task]

    if task not in TASK_TO_MODEL:
        raise ValueError(f"Unknown task: {task}. Valid: {list(TASK_TO_MODEL.keys())}")

    model_path = TASK_TO_MODEL[task]
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found for task '{task}': {model_path.resolve()}")

    ckpt = torch.load(model_path, map_location=device)
    meta = ckpt["meta"]
    idx_to_class = meta["idx_to_class"]
    num_classes = int(meta["num_classes"])

    m = build_resnet50(num_classes=num_classes, pretrained=False).to(device)
    m.load_state_dict(ckpt["model_state_dict"])
    m.eval()

    _model_cache[task] = (m, idx_to_class)
    return _model_cache[task]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": device,
        "available_tasks": list(TASK_TO_MODEL.keys()),
        "cached_models": list(_model_cache.keys()),
    }


@app.post("/predict")
async def predict(
    task: str = "xray_pneumonia",
    file: UploadFile = File(...),
    threshold: float = 0.5
):
    model, idx_to_class = load_task_model(task)

    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")

    tfm = build_eval_transform(224)
    x = tfm(img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(probs.argmax())
    pred_label = idx_to_class[pred_idx]
    conf = float(probs[pred_idx])

    out = {
        "task": task,
        "pred_label": pred_label,
        "confidence": conf,
        "all_probs": {idx_to_class[i]: float(probs[i]) for i in range(len(probs))}
    }

    # Only add binary decision logic for binary tasks
    if len(probs) == 2:
        pos_prob = float(probs[1])
        decision = "POSITIVE" if pos_prob >= threshold else "NEGATIVE"
        out.update({"positive_prob": pos_prob, "decision": decision})

    return out
