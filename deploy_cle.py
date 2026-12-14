"""Run the archived CLE configuration with strict checkpoint integrity checks."""
import argparse
import csv
import importlib
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
import torch

from cle_study import CLASSES, SEEDS, infer, load_original, loader, score, setup, sha256, write_json

DEFAULT = Path("experiment_data/optimization/selected")


def locked(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}")
    return path


def bundle_path(root, entry):
    return locked(root / entry["path"], entry["sha256"])


def load_winner(family, seed, root, descriptor):
    model, baseline = load_original(family, seed)
    locked(baseline, descriptor["source_sha256"])
    variant = descriptor.get("variant", "base")
    if variant != "base":
        module = importlib.import_module(f"models.optimize.{family}_study")
        model = module.configure(model, variant)
    if "checkpoint" in descriptor:
        file = bundle_path(root, descriptor["checkpoint"])
        model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=True)
    if "head" in descriptor:
        with np.load(bundle_path(root, descriptor["head"])) as f, torch.no_grad():
            model.head.weight.copy_(torch.from_numpy(f["weight"]))
            model.head.bias.copy_(torch.from_numpy(f["bias"]))
    return model.cuda().eval()


def standard(model, seed, split, runtime):
    data = loader(split, seed, 48, 2)
    v = runtime.get("views", 1)
    z = infer(model, data, v).astype(np.float64)
    return data.dataset.names, data.dataset.labels, softmax(z.mean(1), axis=-1), v


def sf_phase_scale(model, seed, split, runtime, spec):
    from sf_stability import combine, groups
    from sf_cycle import bank

    name, mode = runtime["group"], runtime["pool"]
    count = 4 if name.startswith(("native", "scale")) else 8
    native_data = loader(split, seed, 48, 2)
    x = {"native": infer(model, native_data, count).astype(np.float64)}
    calls = count
    if name.startswith("scale") or name == "joint":
        for key, resize in (("smaller", 240), ("larger", 272)):
            aux = loader(split, seed, 48, 2, crop=resize)
            if not np.array_equal(aux.dataset.names, native_data.dataset.names):
                raise ValueError("Scale phase sample order differs")
            x[key] = infer(model, aux, 4).astype(np.float64)
            calls += 4
    shifts = None
    if name.endswith("shift") or name == "joint":
        shifts, _, paths = bank(model, split, seed)
        if not np.array_equal(paths, native_data.dataset.names):
            raise ValueError("Shift views sample order differs")
        shifts = shifts.astype(np.float64)
        calls += shifts.shape[1]
    pooled = combine(groups(x, shifts, name, mode), mode, .3)
    z = pooled + spec["validation_bias"] * np.array([-1.,1.,0.])
    return native_data.dataset.names, native_data.dataset.labels, softmax(z, axis=1), calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEFAULT)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--split", choices=("val","test"), default="test")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    setup(a.seed)
    selected = json.loads((a.bundle/"manifest.json").read_text())
    spec = selected["seeds"][str(a.seed)]
    model = load_winner(selected["family"], a.seed, a.bundle, spec)
    runtime = selected["runtime"]
    if runtime["kind"] == "sf_phase_scale":
        paths, labels, probs, calls = sf_phase_scale(model, a.seed, a.split, runtime, spec)
    else:
        paths, labels, probs, calls = standard(model, a.seed, a.split, runtime)
    met = score(labels, probs)
    met.update(seed=a.seed, split=a.split, forward_calls=calls, name=selected["name"])
    a.out.mkdir(parents=True, exist_ok=True)
    write_json(a.out/"metrics.json", met)
    with (a.out/"predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("sample","target","prediction",*CLASSES))
        for p, y, pr in zip(paths,labels,probs,strict=True):
            writer.writerow((p, CLASSES[y], CLASSES[pr.argmax()], *pr))
    print(selected["name"], a.seed, a.split, met["macro_f1"], calls, flush=True)


if __name__ == "__main__":
    main()
