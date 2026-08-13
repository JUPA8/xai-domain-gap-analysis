# HISTORICAL REPRODUCTION - NOT THE FINAL PIPELINE.
#
# Re-runs the V1 checkpoint so the V1 -> V2 correction can be shown with numbers instead of
# recalled from a transcript. Everything written here describes the OLD model and is marked
# as such; none of it may be used as a current result.
#
# Two geometries are evaluated because the whole point of DEF-1 is that they differ:
#   512 centre crop - what val/test actually used, reproduces test_results.json
#   224 centre crop - what every V1 attribution used
#
# Run:  KMP_DUPLICATE_LIB_OK=TRUE python scripts/historical_v1_reproduction.py

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from data_v2 import load_splits
from model import create_model

OUT = ROOT / "outputs/v2/historical"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def v1_preprocess(path, size):
    """V1 geometry: centre crop at `size` from the native image, no resize."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    img = TF.center_crop(img, [size, size]) if (w >= size and h >= size) \
        else TF.resize(img, [size, size])
    return TF.normalize(TF.to_tensor(img), list(MEAN), list(STD))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ck = torch.load(ROOT / "archive/legacy_v1/best_model.pt", map_location="cpu", weights_only=False)
    model = create_model(backbone="resnet18", pretrained=False, hidden_dim=512,
                         dropout_rate=0.3)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    print(f"V1 checkpoint: epoch {ck['epoch']+1}, stored val_loss {ck['val_loss']:.6f}")

    splits = load_splits()
    rows, summary = [], {}
    for size in (512, 224):
        logits, labels = [], []
        for i in range(0, len(splits["test"]), 20):
            batch = splits["test"][i:i + 20]
            xs = torch.stack([v1_preprocess(p, size) for p, _ in batch])
            with torch.no_grad():
                logits.append(model(xs).squeeze(1))
            labels += [l for _, l in batch]
        lg = torch.cat(logits).numpy()
        y = np.array(labels, float)
        pred = (lg > 0).astype(float)
        acc = float((pred == y).mean())
        loss = float(np.mean(np.logaddexp(0, lg) - y * lg))
        summary[f"crop_{size}"] = {
            "accuracy": acc, "loss": loss,
            "mean_abs_logit": float(np.abs(lg).mean()),
            "logit_min": float(lg.min()), "logit_max": float(lg.max()),
            "mean_predicted_class_prob": float(np.mean(
                np.where(y == 1, 1 / (1 + np.exp(-lg)), 1 - 1 / (1 + np.exp(-lg))))),
        }
        print(f"  crop {size}: acc={acc:.4f}  loss={loss:.4f}  "
              f"mean|logit|={np.abs(lg).mean():.3f}")
        for (p, l), z in zip(splits["test"], lg):
            rows.append({"crop": size, "path": str(p.relative_to(ROOT)), "label": int(l),
                         "logit": round(float(z), 6)})

    with open(OUT / "v1_test_logits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["crop", "path", "label", "logit"])
        w.writeheader()
        w.writerows(rows)

    out = {
        "WARNING": "HISTORICAL REPRODUCTION - describes the OLD V1 model. Not a current result.",
        "checkpoint": "archive/legacy_v1/best_model.pt",
        "checkpoint_epoch": ck["epoch"] + 1,
        "stored_val_loss": ck["val_loss"],
        "training_history": ck.get("history", {}),
        "test_metrics_by_geometry": summary,
        "note": "crop_512 reproduces test_results.json (accuracy 1.0, loss 0.5198560857772827); "
                "crop_224 is the geometry every V1 attribution actually used.",
    }
    json.dump(out, open(OUT / "v1_reproduction.json", "w"), indent=2)
    print(f"\nsaved -> {OUT/'v1_test_logits.csv'}")
    print(f"saved -> {OUT/'v1_reproduction.json'}")


if __name__ == "__main__":
    main()
