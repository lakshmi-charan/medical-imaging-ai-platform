from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.models import build_resnet50


def build_eval_transform(image_size: int = 224):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


@torch.no_grad()
def predict_image(task: str, image_path: str, threshold: float = 0.5):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model_path = Path("artifacts") / f"best_model_{task}.pt"
    if not model_path.exists():
        # backward compatibility for your first X-ray run
        if task == "xray_pneumonia" and (Path("artifacts") / "best_model.pt").exists():
            model_path = Path("artifacts") / "best_model.pt"
        else:
            raise FileNotFoundError(f"Model not found: {model_path}")

    ckpt = torch.load(model_path, map_location=device)
    meta = ckpt["meta"]
    idx_to_class = meta["idx_to_class"]
    num_classes = int(meta["num_classes"])

    model = build_resnet50(num_classes=num_classes, pretrained=False).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    tfm = build_eval_transform(image_size=224)
    img = Image.open(image_path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)

    logits = model(x)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(probs.argmax())
    pred_label = idx_to_class[pred_idx]
    conf = float(probs[pred_idx])

    out = {
        "task": task,
        "model_path": str(model_path),
        "pred_label": pred_label,
        "confidence": conf,
        "all_probs": {idx_to_class[i]: float(probs[i]) for i in range(len(probs))}
    }

    # Decision logic only for binary tasks
    if len(probs) == 2:
        pos_prob = float(probs[1])
        decision = "POSITIVE" if pos_prob >= threshold else "NEGATIVE"
        out.update({"positive_prob": pos_prob, "decision": decision})

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="xray_pneumonia",
                        choices=["xray_pneumonia", "mri_brain_tumor"])
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    print(predict_image(args.task, args.image, args.threshold))


if __name__ == "__main__":
    main()
