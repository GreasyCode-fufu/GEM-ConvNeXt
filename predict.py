"""Predict on one image or replay a CLE split with a published GEM configuration."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import softmax
import torch
from torchvision import transforms

from models.optimize.convnext_cle_v5 import convnext_v5xrm2, convnext_v6f


ROOT = Path(__file__).resolve().parent
CLASSES = ("Benign_lesions", "Malignant_lesions", "body_of_stomach_normal")
FACTORIES = {"convnext_v6f": convnext_v6f, "convnext_v5xrm2": convnext_v5xrm2}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
NORMALIZE = transforms.Normalize((.485, .456, .406), (.229, .224, .225))


def load_model(spec, weights_dir, device):
    path = weights_dir / spec["file"]
    with path.open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch for {path}")
    model = FACTORIES[spec["model"]](num_classes=len(CLASSES))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def preprocess(short_side):
    return transforms.Compose([
        transforms.Resize(short_side), transforms.CenterCrop(224),
        transforms.ToTensor(), NORMALIZE,
    ])


def combine(wide, anchor, calibration, method, adjustment):
    if method == "anchored":
        logits = .78 * wide.mean(axis=2) + .22 * anchor
    elif method == "temperature3":
        logits = 3 * np.log(softmax(wide / 3, axis=-1).mean(axis=2).clip(1e-12))
    else:
        raise ValueError(f"Unknown view method: {method}")
    logits -= logits.mean(axis=-1, keepdims=True)
    weights = softmax(calibration[:2])
    logits = np.einsum("bmc,m->bc", logits, weights)
    probabilities = softmax(np.exp(calibration[2]) * logits + calibration[3:], axis=1)
    if adjustment is None:
        return probabilities
    kind, lesion, malignancy = adjustment
    if kind != "log":
        raise ValueError(f"Unknown decision offset: {kind}")
    offset = np.array([-.5 * malignancy, .5 * malignancy, -lesion])
    return softmax(np.log(probabilities.clip(1e-11, 1 - 1e-11)) + offset, axis=1)


@torch.inference_mode()
def read_logits(models, paths, device, include_anchor):
    wide_transform = preprocess(224)
    anchor_transform = preprocess(256)
    wide_batch = []
    anchor_batch = []
    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGB")
            wide_batch.append(wide_transform(image))
            if include_anchor:
                anchor_batch.append(anchor_transform(image))
    wide = torch.stack(wide_batch).to(device)
    wide_views = (wide, wide.flip((-1,)), wide.flip((-2,)), wide.flip((-2, -1)))
    wide_logits = torch.stack([
        torch.stack([model(view).float().cpu() for view in wide_views], dim=1)
        for model in models
    ], dim=1)
    anchor_logits = None
    if include_anchor:
        anchor = torch.stack(anchor_batch).to(device)
        anchor_logits = torch.stack([model(anchor).float().cpu() for model in models], dim=1)
        anchor_logits = anchor_logits.numpy().astype(np.float64)
    return wide_logits.numpy().astype(np.float64), anchor_logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--split-dir", type=Path, help="CLE split with the three documented class folders")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/winner.json")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, help="Optional predictions CSV, kept on the local machine")
    parser.add_argument("--without-exploratory-offset", action="store_true")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    config = json.loads(args.config.read_text(encoding="utf-8"))
    spec = config["seeds"][str(args.seed)]
    models = [load_model(checkpoint, args.weights_dir, args.device) for checkpoint in spec["checkpoints"]]
    if args.image:
        paths, labels = [args.image], []
    else:
        paths, labels = [], []
        for index, label in enumerate(CLASSES):
            folder = args.split_dir / label
            if not folder.is_dir():
                parser.error(f"Missing class directory: {folder}")
            images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
            if not images:
                parser.error(f"Empty class directory: {folder}")
            paths.extend(images)
            labels.extend([index] * len(images))
    calibration = np.asarray(spec["calibration"], dtype=np.float64)
    adjustment = None if args.without_exploratory_offset else config["adjustment"]
    blocks = []
    for start in range(0, len(paths), args.batch_size):
        wide, anchor = read_logits(models, paths[start:start + args.batch_size], args.device,
                                   config["view_method"] == "anchored")
        blocks.append(combine(wide, anchor, calibration, config["view_method"], adjustment))
    probabilities = np.concatenate(blocks)
    predicted = probabilities.argmax(axis=1)
    if args.output:
        with args.output.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("file", "predicted", *CLASSES))
            for path, cls, row in zip(paths, predicted, probabilities, strict=True):
                name = path.relative_to(args.split_dir) if args.split_dir else path.name
                writer.writerow((name.as_posix() if isinstance(name, Path) else name, CLASSES[cls], *row))
    if labels:
        cm = np.bincount(np.asarray(labels) * 3 + predicted, minlength=9).reshape(3, 3)
        macro_f1 = np.mean(2 * cm.diagonal() / (cm.sum(axis=0) + cm.sum(axis=1)))
        result = {"macro_f1": macro_f1, "accuracy": float(np.trace(cm) / len(paths)),
                  "confusion_matrix": cm.tolist(), "rows": len(paths)}
    else:
        result = {"prediction": CLASSES[predicted[0]], "class_probabilities": dict(zip(CLASSES, probabilities[0]))}
    result.update(seed=args.seed, forwards_per_image=config["views_per_arm"] * len(models))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
