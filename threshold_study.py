"""Matched-seed CLE view banks for the follow-up target."""
import argparse
import json
import importlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cle_study import DATA, FAMILIES, Images, ROOT, NORMALIZE, SEEDS, load_original, loader, setup, sha256, view, write_json
from torchvision import transforms
from torch.utils.data import DataLoader
from deploy_cle import DEFAULT, load_winner

ARMS = {
    "gem": {"native": ("base", None), "warm": ("control", "first/control"),
            "spatial": ("spatial_deep", "spatial/spatial_deep")},
    "sf": {"native": ("base", None), "warm": ("control", "first/control"),
           "band": ("control", "wave_train/band_loss"), "local": ("local", "first/local")},
    "ef": {"native": ("base", None), "warm": ("control", "first/control"),
           "late": ("late_rank", "rank_next/late_rank"), "transfer": ("late_rank", "feature_transfer/late_rank")},
}
VIEWS = [(256, i, 0, 0, 0) for i in range(8)]
VIEWS += [(size, i, 0, 0, 0) for size in (240, 272, 224) for i in (0, 1, 2, 3)]
VIEWS += [(256, i, dy, dx, 0) for dy, dx, i in ((5, 5, 0), (-5, -5, 0), (5, -5, 0), (-5, 5, 0),
                                                  (8, 0, 4), (0, 8, 5), (-8, 0, 6), (0, -8, 7))]
VIEWS += [(256, i, 0, 0, kind) for kind in (-1, 1) for i in (0, 3)]

BASE_VIEWS = len(VIEWS)
VIEWS += [(256, orientation, 0, 0, angle) for angle in (-18, -9, 9, 18)
          for orientation in (0, 1, 4)]
TILT_VIEWS=len(VIEWS)
VIEWS += [(int(size*1.143), orientation, 0, 0, size) for size in (256,288)
          for orientation in range(8)]
RES_VIEWS=len(VIEWS)
VIEWS += [(256, orientation, 0, 0, code) for code in (101,102,111,112)
          for orientation in (0,1,4,7)]
PHOTO_VIEWS=len(VIEWS)
VIEWS += [(256,orientation,0,0,code) for code in (121,122,123) for orientation in (0,1,4,7)]


def brightness_center(x, style):
    """Use a clipped image-derived coordinate change while keeping field size bounded."""
    mu=x.new_tensor((.485,.456,.406))[None,:,None,None]
    sigma=x.new_tensor((.229,.224,.225))[None,:,None,None]
    raw=(x*sigma+mu).mean(1,keepdim=True).float()
    bottom=torch.quantile(raw.flatten(1),.12,dim=1)[:,None,None,None]
    mass=(F.avg_pool2d((raw-bottom).clamp_min(0),9,1,4,count_include_pad=False)+1e-4).sqrt()
    h,w=x.shape[-2:]
    line_y=(torch.arange(h,device=x.device)+.5)*(2./h)-1.
    line_x=(torch.arange(w,device=x.device)+.5)*(2./w)-1.
    center_x=(mass*line_x[None,None,None,:]).sum((-1,-2))/mass.sum((-1,-2))
    center_y=(mass*line_y[None,None,:,None]).sum((-1,-2))/mass.sum((-1,-2))
    trans=torch.cat((center_x,center_y),dim=1).clamp(-.065,.065)
    scale,gain={121:(1.,.65),122:(.96,1.),123:(1.035,1.)}[style]
    transform=x.new_tensor(((scale,0.,0.),(0.,scale,0.))).expand(len(x),2,3).clone()
    transform[:,:,2]=gain*trans.to(x.dtype)
    grid=F.affine_grid(transform,x.shape,align_corners=False)
    return F.grid_sample(x,grid,mode="bilinear",padding_mode="reflection",align_corners=False)


def augment(x, orientation, y, z, contrast):
    if y or z:
        h, w = x.shape[-2:]
        pad = (max(z, 0), max(-z, 0), max(y, 0), max(-y, 0))
        a, b = max(-y, 0), max(-z, 0)
        x = F.pad(x, pad, mode="reflect")[..., a:a+h, b:b+w]
    if 1<abs(contrast)<90:
        angle=math.radians(contrast)
        sine,cosine=math.sin(angle),math.cos(angle)
        mat=x.new_tensor([[cosine,-sine,0],[sine,cosine,0]]).expand(len(x),2,3)
        grid=F.affine_grid(mat,x.shape,align_corners=False)
        x=F.grid_sample(x,grid,mode="bilinear",padding_mode="reflection",align_corners=False)
    elif 120<contrast<124:
        x=brightness_center(x,contrast)
    elif 100<contrast<120:
        mu=x.new_tensor((.485,.456,.406))[None,:,None,None]
        sigma=x.new_tensor((.229,.224,.225))[None,:,None,None]
        raw=(x*sigma+mu).clamp(1e-5,1.)
        if contrast in (101,102):
            exponent=.84 if contrast==101 else 1.18
            changed=raw.pow(exponent)
        else:
            base=F.avg_pool2d(raw,11,stride=1,padding=5,count_include_pad=False)
            level=.18 if contrast==111 else -.18
            changed=(raw+level*(raw-base)).clamp(0,1)
        x=(changed-mu)/sigma
    elif contrast in (-1,1):
        avg = F.avg_pool2d(x, 7, stride=1, padding=3, count_include_pad=False)
        x = x + contrast*.22*(x-avg)
    return view(x, orientation)


FAMILY_ABLATIONS={
    "gem": {"msponly":("convnext_v2m","weights_cle_ac_v1_c",""),
            "xrm":("convnext_v5xrm2","weights_cle_ac_v1_c","")},
    "sf": {"late_only":("convnext_v2bc4","weights_cle_ac_v1","-1"),
           "stem_wr":("convnext_v2abc","weights_cle_ac_v1","")},
    "ef": {"rank_only":("convnext_svd","weights_cle_ac_v1",""),
           "fourier_only":("convnext_fgc","weights_cle_ac_v1","")},
}


def ablation(family,arm,seed):
    model,series,suffix=FAMILY_ABLATIONS[family][arm.removeprefix("arch_")]
    folder=ROOT/series/f"{model}_seed{seed}"/(model+suffix)
    info=json.loads((folder/"run_meta.json").read_text())
    if (info["seed"]!=seed or info["model"]!=model or
        Path(info["data_path_val"]).resolve()!=(DATA/"val").resolve() or
        Path(info["data_path_train"]).resolve()!=(DATA/"train").resolve() or
        info["norm_mean"]!=[.485,.456,.406] or info["norm_std"]!=[.229,.224,.225]):
        raise ValueError(f"Ablation train/val/normalization provenance differs: {folder}")
    path=folder/"model_best.pth"
    factory=getattr(importlib.import_module("models.optimize."+FAMILIES[family][0]),model)
    network=factory(num_classes=3)
    network.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    return network.cuda().eval(),{"source":str(path),"source_sha256":sha256(path),"model":model}



def build(family, arm, seed):
    if arm.startswith("arch_"):
        return ablation(family,arm,seed)
    if arm in ("selected", "tilt", "resolution", "photometric", "aperture"):
        bundle = json.loads((DEFAULT/"manifest.json").read_text())
        spec = bundle["seeds"][str(seed)]
        model=load_winner(family, seed, DEFAULT, spec)
        if arm in ("resolution","photometric","aperture") and family=="ef":
            from ef_fourier_canvas import install

            model=install(model)
        return model,spec
    model, source = load_original(family, seed)
    builder, relative = ARMS[family][arm]
    meta = {"source": str(source), "source_sha256": sha256(source), "variant":builder}
    if relative:
        module = __import__(f"models.optimize.{family}_study", fromlist=["configure"])
        model = module.configure(model, builder)
        checkpoint = Path("runs")/relative/str(seed)/"best.pth"
        model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
        meta.update(checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint))
    return model.cuda().eval(), meta


@torch.inference_mode()
def bank(model, seed, split, recipes):
    sizes = sorted({(r[0], r[4] if r[4]>=256 else 224) for r in recipes})
    got, labels, names = {}, None, None
    for size,width in sizes:
        if split=="train":
            dataset=Images("train",crop=size)
            data=DataLoader(dataset,batch_size=48,shuffle=False,num_workers=2,pin_memory=True)
        else:
            data=loader(split,seed,48,2,crop=size)
        if width!=224 or split=="train":
            data.dataset.transform=transforms.Compose([transforms.Resize(size),transforms.CenterCrop(width),
                                                       transforms.ToTensor(),NORMALIZE])
        if names is not None and not np.array_equal(names, data.dataset.names):
            raise ValueError("Mismatched image order")
        names, labels = data.dataset.names, data.dataset.labels
        selected = [v for v in recipes if v[0] == size and (v[4] if v[4]>=256 else 224)==width]
        batches=[]
        for x,_ in data:
            x=x.cuda(non_blocking=True)
            batches.append(torch.stack([model(augment(x,*v[1:])).float().cpu() for v in selected],dim=1))
        result = torch.cat(batches).numpy()
        got.update({key:result[:,i] for i,key in enumerate(selected)})
    return np.stack([got[v] for v in recipes],axis=1), labels, names


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family",choices=ARMS,required=True)
    p.add_argument("--arm",required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--compact",action="store_true")
    p.add_argument("--extend",action="store_true")
    p.add_argument("--resolution",action="store_true")
    p.add_argument("--photometric",action="store_true")
    p.add_argument("--aperture",action="store_true")
    a=p.parse_args()
    setup(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    m,source=build(a.family,a.arm,a.seed)
    recipes=VIEWS[:8] if a.compact else VIEWS[:BASE_VIEWS]
    if a.extend:
        recipes=VIEWS[:TILT_VIEWS]
    if a.resolution:
        recipes=VIEWS[:RES_VIEWS]
    if a.photometric:
        recipes=VIEWS[:PHOTO_VIEWS]
    if a.aperture:
        recipes=VIEWS
    for split in ("val","test"):
        if a.extend or a.resolution or a.photometric or a.aperture:
            if a.aperture:
                known,start="photometric",PHOTO_VIEWS
            elif a.photometric:
                known,start="resolution",RES_VIEWS
            elif a.resolution:
                known,start="tilt",TILT_VIEWS
            else:
                known,start="selected",BASE_VIEWS
            with np.load(Path("runs/threshold")/known/str(a.seed)/f"{split}.npz") as reference:
                extra, y, paths=bank(m,a.seed,split,recipes[start:])
                if not np.array_equal(paths,reference["paths"]) or not np.array_equal(reference["views"],np.array(recipes[:start])):
                    raise ValueError("Geometric view base differs")
                z=np.concatenate([reference["logits"],extra],axis=1)
        else:
            z,y,paths=bank(m,a.seed,split,recipes)
        tmp=a.out/f"{split}.tmp.npz"
        np.savez_compressed(tmp,logits=z,labels=y,paths=paths,views=recipes)
        tmp.replace(a.out/f"{split}.npz")
        print(a.seed,a.arm,split,z.shape,flush=True)
    write_json(a.out/"source.json",source)


if __name__=="__main__":
    main()
