"""Claude independent mechanism analysis of GEM-ConvNeXt vs ConvNeXt-T baseline.
Read-only w.r.t. project files; writes only to OUT."""
import json, os, sys, math
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
from scipy.stats import binomtest
from sklearn import metrics

PROJ = Path("/home/login/data/cle/auto/prueNetwork/GEM-ConvNeXt-copy")
os.chdir(PROJ); sys.path.insert(0, str(PROJ))
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
from cle_study import Images, ROOT, score
from models.optimize.convnext_cle_v5 import _v5, convnext_v6f, convnext_v2m, convnext_v5xrm2
from models.Convnext import convnext_tiny

SEEDS = (42, 43, 44)
W = ROOT / "weights_cle_ac_v1_c"
dev = "cuda" if torch.cuda.is_available() else "cpu"
res = {"device": dev}

def f1(y, p): return metrics.f1_score(y, p, average="macro")
def mrec(y, p): return float(((p == 1) & (y == 1)).sum() / (y == 1).sum())

# ---------- 1. load single-forward test logits for 4 ablation arms ----------
def npz_logits(arm, seed):
    with np.load(f"runs/threshold/{arm}/{seed}/test.npz") as f:
        return f["logits"][:, 0].astype(np.float64), f["labels"], f["paths"]

test_ds = Images("test")
y_ref = test_ds.labels
@torch.inference_mode()
def run(model, ds, bs=48, hook=None):
    model = model.to(dev).eval(); out = []
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
    for x, _ in dl:
        out.append(model(x.to(dev)).float().cpu())
    return torch.cat(out).numpy().astype(np.float64)

def ckpt(name, seed): return W / f"{name}_seed{seed}" / name / "model_best.pth"

logits = {k: {} for k in ("baseline", "+MSP", "+MSP+DCH", "GEM")}
for s in SEEDS:
    z, y, paths = npz_logits("convnext_original", s); assert (y == y_ref).all(); logits["baseline"][s] = z
    z, y, _ = npz_logits("arch_msponly", s); logits["+MSP"][s] = z
    z, y, _ = npz_logits("native", s); logits["GEM"][s] = z
    m = _v5(3)  # default head_mode 'ch' == MSP+DCH (v2c)
    sd = torch.load(ckpt("convnext_v2c", s), map_location="cpu", weights_only=True)
    try:
        m.load_state_dict(sd, strict=True)
        logits["+MSP+DCH"][s] = run(m, test_ds)
    except Exception as e:
        res.setdefault("v2c_load_error", str(e)[:400])

arms = [a for a in logits if len(logits[a]) == 3]
table = {}
for a in arms:
    rows = []
    for s in SEEDS:
        p = logits[a][s].argmax(1)
        rows.append(dict(seed=s, macro_f1=f1(y_ref, p), acc=metrics.accuracy_score(y_ref, p),
                         malignant_recall=mrec(y_ref, p), errors=int((p != y_ref).sum()),
                         auc=metrics.roc_auc_score(y_ref, softmax(logits[a][s], 1), multi_class="ovr")))
    table[a] = rows
res["single_forward_table"] = table

# ---------- 2. paired statistics vs baseline ----------
rng = np.random.default_rng(2026)
B = 10000
n = len(y_ref)
idx = rng.integers(0, n, size=(B, n))
def paired(a, b="baseline"):
    out = {"per_seed": []}
    for s in SEEDS:
        pa, pb = logits[a][s].argmax(1), logits[b][s].argmax(1)
        ca, cb = pa == y_ref, pb == y_ref
        b01 = int((ca & ~cb).sum()); b10 = int((~ca & cb).sum())
        pv = binomtest(b01, b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
        out["per_seed"].append(dict(seed=s, new_right_base_wrong=b01, new_wrong_base_right=b10, mcnemar_exact_p=pv))
    # seed-averaged paired bootstrap of delta macro-F1 and malignant recall
    preds_a = np.stack([logits[a][s].argmax(1) for s in SEEDS]); preds_b = np.stack([logits[b][s].argmax(1) for s in SEEDS])
    d_f1 = np.empty(B); d_mr = np.empty(B)
    for i in range(B):
        j = idx[i]; yy = y_ref[j]
        d_f1[i] = np.mean([f1(yy, preds_a[k][j]) - f1(yy, preds_b[k][j]) for k in range(3)])
        d_mr[i] = np.mean([mrec(yy, preds_a[k][j]) - mrec(yy, preds_b[k][j]) for k in range(3)])
    obs = np.mean([f1(y_ref, preds_a[k]) - f1(y_ref, preds_b[k]) for k in range(3)])
    obs_mr = np.mean([mrec(y_ref, preds_a[k]) - mrec(y_ref, preds_b[k]) for k in range(3)])
    out["delta_macro_f1_mean"] = obs; out["delta_macro_f1_ci95"] = np.percentile(d_f1, [2.5, 97.5]).tolist()
    out["p_boot_delta_f1_le0"] = float((d_f1 <= 0).mean())
    out["delta_malig_recall_mean"] = obs_mr; out["delta_malig_recall_ci95"] = np.percentile(d_mr, [2.5, 97.5]).tolist()
    out["p_boot_delta_mr_le0"] = float((d_mr <= 0).mean())
    return out
res["paired_vs_baseline"] = {a: paired(a) for a in arms if a != "baseline"}
if "+MSP+DCH" in arms:
    res["paired_GEM_vs_MSPDCH"] = paired("GEM", "+MSP+DCH")
res["paired_MSP_DCH_vs_MSP"] = paired("+MSP+DCH", "+MSP") if "+MSP+DCH" in arms else None

# ---------- 3. DCH scale-contribution analysis (GEM final) ----------
scale_names = ("stage4", "stage3", "stage2")
dch = {}
for s in SEEDS:
    sd = torch.load(ckpt("convnext_v6f", s), map_location="cpu", weights_only=True)
    Wh = sd["head.weight"].double().numpy().reshape(3, 3, 768)  # class, scale, dim
    bh = sd["head.bias"].double().numpy()
    with np.load(f"runs/evidence/{s}/features_test.npz") as f:
        Xt = f["features"][:, 0].astype(np.float64).reshape(-1, 3, 768); yt = f["labels"]; Lt = f["logits"][:, 0]
    with np.load(f"runs/evidence/{s}/features_train.npz") as f:
        Xtr = f["features"][:, 0].astype(np.float64).reshape(-1, 3, 768)
    e = np.einsum("nsd,csd->nsc", Xt, Wh)  # per-scale class evidence
    z = e.sum(1) + bh
    rec_err = float(np.abs(z - Lt).max())
    pz = z.argmax(1)
    # centered evidence variance share (how much each scale moves logits across images)
    ec = e - e.mean(0, keepdims=True)
    var_s = (ec ** 2).sum((0, 2)); share = (var_s / var_s.sum()).tolist()
    # margin contribution for the true class vs best other class
    contrib = {}
    for k, nm in enumerate(scale_names):
        Xm = Xt.copy(); Xm[:, k] = Xtr[:, k].mean(0)  # replace scale k by its train mean (mean imputation)
        pk = (np.einsum("nsd,csd->nc", Xm, Wh) + bh).argmax(1)
        Xo = np.repeat(Xtr.mean(0, keepdims=True), len(Xt), 0); Xo[:, k] = Xt[:, k]  # keep only scale k
        po = (np.einsum("nsd,csd->nc", Xo, Wh) + bh).argmax(1)
        contrib[nm] = dict(weight_fro=float(np.linalg.norm(Wh[:, k])),
                           drop_scale_f1=f1(yt, pk), drop_scale_malig_recall=mrec(yt, pk),
                           drop_scale_flips=int((pk != pz).sum()),
                           only_scale_f1=f1(yt, po), only_scale_malig_recall=mrec(yt, po))
    # stage4-only head re-fit? (not done: would need training) ; report full
    dch[s] = dict(logit_reconstruction_max_abs_err=rec_err, full_f1=f1(yt, pz), full_malig_recall=mrec(yt, pz),
                  evidence_variance_share=dict(zip(scale_names, share)), scales=contrib)
res["dch_scale_analysis"] = dch

# ---------- 4. FGS stem weights + test-time gradient-channel ablation ----------
imnet = torch.load("/home/login/data/cle/sunfuxiang/classifyML/pth/convnext_tiny_1k_224_ema.pth", map_location="cpu", weights_only=False)
imnet = imnet.get("model", imnet)
w0 = imnet["downsample_layers.0.0.weight"].double()
fgs = {}
class NoGrad(torch.nn.Module):
    """Wrap FGStem: feed zero gradient channel (== remove FGS evidence)."""
    def __init__(self, stem): super().__init__(); self.stem = stem
    def forward(self, x):
        z = torch.zeros_like(x[:, :1]); return self.stem.conv(torch.cat([x, z], 1))
for s in SEEDS:
    sd = torch.load(ckpt("convnext_v6f", s), map_location="cpu", weights_only=True)
    w = sd["downsample_layers.0.0.conv.weight"].double()  # (96,4,4,4)
    per_ch = [float(w[:, c].norm()) for c in range(4)]
    m = convnext_v6f(3); m.load_state_dict(sd, strict=True)
    # energy ratio of grad-channel contribution at stem output on test images (first 192 imgs)
    sub = torch.utils.data.Subset(test_ds, list(range(0, 576, 3)))
    stem = m.downsample_layers[0][0].to(dev).eval()
    num = den = 0.
    with torch.inference_mode():
        for x, _ in torch.utils.data.DataLoader(sub, batch_size=48):
            x = x.to(dev)
            g = x.float().mean(1, keepdim=True)
            gx = torch.nn.functional.conv2d(g, stem.sobel_x, padding=1); gy = torch.nn.functional.conv2d(g, stem.sobel_y, padding=1)
            mag = torch.hypot(gx, gy); mag = (mag - mag.mean((2, 3), keepdim=True)) / (mag.std((2, 3), keepdim=True) + 1e-5)
            wc = stem.conv.weight
            out_rgb = torch.nn.functional.conv2d(x, wc[:, :3], stride=4)
            out_g = torch.nn.functional.conv2d(mag, wc[:, 3:], stride=4)
            num += float((out_g ** 2).sum()); den += float((out_rgb ** 2).sum())
    z_full = run(m, test_ds)
    m.downsample_layers[0][0] = NoGrad(m.downsample_layers[0][0])
    z_ng = run(m, test_ds)
    pf, pn = z_full.argmax(1), z_ng.argmax(1)
    fgs[s] = dict(stem_channel_fro_norm=dict(zip(("R", "G", "B", "Sobel"), per_ch)),
                  imagenet_rgb_fro_norm=[float(w0[:, c].norm()) for c in range(3)],
                  rgb_drift_rel=float((w[:, :3] - w0).norm() / w0.norm()),
                  grad_to_rgb_stem_energy_ratio=num / den,
                  full_f1=f1(y_ref, pf), full_malig_recall=mrec(y_ref, pf),
                  zero_grad_channel_f1=f1(y_ref, pn), zero_grad_channel_malig_recall=mrec(y_ref, pn),
                  zero_grad_channel_flips=int((pf != pn).sum()),
                  matches_cached_native=bool((pf == logits["GEM"][s].argmax(1)).all()))
res["fgs_analysis"] = fgs

# ---------- 5. MSP commutation check (projection then GAP == GAP then projection) ----------
m = convnext_v6f(3).double().eval()
f2 = torch.randn(2, 192, 28, 28, dtype=torch.float64)
a = m.msf2_p2(f2).mean([-2, -1]); b = torch.nn.functional.linear(f2.mean([-2, -1]), m.msf2_p2.weight[..., 0, 0])
res["msp_commutation_max_abs_err"] = float((a - b).abs().max())
res["msp_macs_proj_then_pool_M"] = (192 * 768 * 28 * 28 + 384 * 768 * 14 * 14) / 1e6
res["msp_macs_pool_then_proj_M"] = (192 * 768 + 384 * 768) / 1e6

# ---------- 6. XRM gate magnitude (arm used in final fusion) ----------
xrm = {}
for s in SEEDS:
    m = convnext_v5xrm2(3); m.load_state_dict(torch.load(ckpt("convnext_v5xrm2", s), map_location="cpu", weights_only=True), strict=True)
    m = m.to(dev).eval(); gates = {"g2": [], "g3": []}
    def hook(mod, inp, out):
        g4 = inp[0]
        for name, lin in zip(("g2", "g3"), mod.linears):
            gates[name].append((1 + torch.tanh(lin(g4))).float().cpu())
    h = m.xrm.register_forward_hook(hook)
    run(m, test_ds); h.remove()
    st = {}
    for k, v in gates.items():
        g = torch.cat(v)
        st[k] = dict(mean_abs_dev_from_1=float((g - 1).abs().mean()), max_abs_dev=float((g - 1).abs().max()),
                     std_across_images=float(g.std(0).mean()))
    xrm[s] = st
res["xrm_gate_stats"] = xrm

def conv(o):
    if isinstance(o, dict): return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [conv(v) for v in o]
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    return o
(OUT / "claude_mechanism_analysis.json").write_text(json.dumps(conv(res), indent=2, ensure_ascii=False))
print(json.dumps(conv(res), indent=1, ensure_ascii=False))
