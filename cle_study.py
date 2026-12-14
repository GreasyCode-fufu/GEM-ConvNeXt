"""Common seed-matched CLE evaluation and warm-start training protocol."""
import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import os
import random
import subprocess

import numpy as np
from PIL import Image
from scipy.special import softmax
from sklearn import metrics
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(os.environ.get("GEM_EXPERIMENT_ROOT", "."))
DATA = Path(os.environ.get("GEM_DATA_DIR", ROOT / "datasets/cle_ac_v1"))
CLASSES = ("Benign_lesions", "Malignant_lesions", "body_of_stomach_normal")
SEEDS = (42, 43, 44)
FAMILIES = {
    "gem": ("convnext_cle_v5", "convnext_v6f", "weights_cle_ac_v1_c"),
    "sf": ("convnext_cle_v2", "convnext_v2bc", "weights_cle_ac_v1"),
    "ef": ("convnext_ep", "convnext_ef", "weights_cle_ac_v1"),
}
NORMALIZE = transforms.Normalize((.485, .456, .406), (.229, .224, .225))


def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    temp = Path(path).with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


class Images(Dataset):
    def __init__(self, split, crop=256):
        base = DATA / split
        self.paths, self.labels = [], []
        for i, name in enumerate(CLASSES):
            group = sorted(p for p in (base / name).iterdir()
                           if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"))
            if not group:
                raise ValueError(f"Missing {split}/{name}")
            self.paths.extend(group)
            self.labels.extend([i] * len(group))
        self.labels = np.array(self.labels, dtype=np.int64)
        self.names = np.array([str(path.relative_to(base)) for path in self.paths])
        ops = [transforms.Resize(crop), transforms.CenterCrop(224)]
        if split == "train":
            ops = [transforms.Resize((256, 256)), transforms.RandomHorizontalFlip(),
                   transforms.RandomVerticalFlip(), transforms.RandomRotation(12), transforms.RandomCrop(224)]
        self.transform = transforms.Compose([*ops, transforms.ToTensor(), NORMALIZE])

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as raw:
            return self.transform(raw.convert("RGB")), self.labels[i]

    def __len__(self):
        return len(self.paths)


def loader(split, seed, batch, workers, crop=256):
    return DataLoader(Images(split, crop), batch_size=batch, shuffle=split == "train",
                      generator=torch.Generator().manual_seed(seed), num_workers=workers,
                      persistent_workers=workers > 0, pin_memory=True)


def load_original(family, seed):
    module, name, directory = FAMILIES[family]
    folder = ROOT / directory / f"{name}_seed{seed}" / name
    weights = folder / "model_best.pth"
    meta = json.loads((folder / "run_meta.json").read_text())
    if (meta["seed"] != seed or meta["model"] != name or meta["num_classes"] != 3
            or Path(meta["data_path_val"]).resolve() != (DATA / "val").resolve()
            or meta["norm_mean"] != [.485, .456, .406] or meta["norm_std"] != [.229, .224, .225]):
        raise ValueError(f"Checkpoint provenance mismatch: {folder}")
    constructor = getattr(importlib.import_module(f"models.optimize.{module}"), name)
    model = constructor(num_classes=3)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    return model, weights


def score(y, probs):
    pred = probs.argmax(1)
    cm = metrics.confusion_matrix(y, pred, labels=np.arange(3))
    spec = [(len(y)-cm[i].sum()-cm[:, i].sum()+cm[i,i])/(len(y)-cm[i].sum()) for i in range(3)]
    return {
        "macro_f1": metrics.f1_score(y, pred, average="macro"),
        "accuracy": metrics.accuracy_score(y, pred),
        "weighted_f1": metrics.f1_score(y, pred, average="weighted"),
        "macro_auc": metrics.roc_auc_score(y, probs, average="macro", multi_class="ovr"),
        "macro_ap": metrics.average_precision_score(np.eye(3)[y], probs, average="macro"),
        "balanced_accuracy": metrics.balanced_accuracy_score(y, pred),
        "macro_precision": metrics.precision_score(y, pred, average="macro", zero_division=0),
        "macro_specificity": float(np.mean(spec)),
        "malignant_recall": float(cm[1, 1]/cm[1].sum()),
        "kappa": metrics.cohen_kappa_score(y, pred),
        "mcc": metrics.matthews_corrcoef(y, pred), "errors": int((pred != y).sum()),
        "confusion_matrix": cm.tolist(),
    }


def view(x, i):
    if i >= 4:
        x = x.transpose(-2, -1)
    if i & 1:
        x = x.flip((-1,))
    if i & 2:
        x = x.flip((-2,))
    return x


@torch.inference_mode()
def infer(model, dataloader, views=1):
    model.eval()
    batches = []
    for x, _ in dataloader:
        x = x.cuda(non_blocking=True)
        batches.append(torch.stack([model(view(x, i)).float().cpu() for i in range(views)], dim=1))
    return torch.cat(batches).numpy()


def train(model, base_lr, epoch_count, seed, batch, workers, out, smoothing):
    training = loader("train", seed, batch, workers)
    val = loader("val", seed, batch, workers)
    groups = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            factor = 1.0 if name.startswith(("upgrade.", "head.")) or ".gate." in name else .25
            groups.setdefault(factor, []).append(param)
    opt = torch.optim.AdamW([{"params": g, "lr": base_lr * r} for r, g in groups.items()], weight_decay=.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(epoch_count, 1), eta_min=2e-6)
    path, best, choice = out / "best.pth", (-1., -float("inf")), 0
    with (out / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("epoch", "train_ce", "val_macro_f1", "val_nll"))
        for epoch in range(epoch_count + 1):
            loss_sum = 0.
            if epoch:
                model.train()
                for x, y in training:
                    x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = nn.functional.cross_entropy(model(x), y, label_smoothing=smoothing)
                    loss.backward()
                    norm = nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    if not torch.isfinite(norm):
                        raise RuntimeError(f"Non-finite gradient at epoch {epoch}")
                    opt.step()
                    loss_sum += loss.item() * len(y)
                schedule.step()
            p = softmax(infer(model, val)[:, 0], axis=1)
            val_f1 = metrics.f1_score(val.dataset.labels, p.argmax(1), average="macro")
            nll = metrics.log_loss(val.dataset.labels, p.astype(np.float64), labels=[0, 1, 2])
            writer.writerow((epoch, loss_sum / len(training.dataset), val_f1, nll))
            f.flush()
            print(f"epoch {epoch} val_f1={val_f1:.6f} nll={nll:.6f}", flush=True)
            if (val_f1, -nll) > best:
                best, choice = (val_f1, -nll), epoch
                torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--variant", default="base")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--smoothing", type=float, default=0.03)
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--views", type=int, default=4, choices=(1, 4, 8))
    args = parser.parse_args()
    setup(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    model, path = load_original(args.family, args.seed)
    if args.variant != "base":
        rule = importlib.import_module(f"models.optimize.{args.family}_study")
        model = rule.configure(model, args.variant)
    model = model.cuda()
    config = {**vars(args), "out": str(args.out), "input_checkpoint": str(path),
              "input_sha256": sha256(path), "parameters": sum(p.numel() for p in model.parameters()),
              "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "dataset": str(DATA)}
    write_json(args.out / "config.json", config)
    if args.epochs:
        config["selected_epoch"] = train(model, args.lr, args.epochs, args.seed, args.batch,
                                         args.workers, args.out, args.smoothing)
        config["checkpoint_sha256"] = sha256(args.out / "best.pth")
    for split in ("val", "test"):
        dataloader = loader(split, args.seed, args.batch, args.workers)
        logits = infer(model, dataloader, args.views)
        labels = dataloader.dataset.labels
        np.savez_compressed(args.out / f"{split}.npz", logits=logits, labels=labels,
                            paths=dataloader.dataset.names)
        config[split] = {
            str(n): score(labels, softmax(logits[:, :n].mean(1), axis=1))
            for n in (1, 4, 8) if n <= args.views
        }
        print(split, config[split]["1"]["macro_f1"], flush=True)
    write_json(args.out / "metrics.json", config)


if __name__ == "__main__":
    main()
