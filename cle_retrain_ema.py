"""Independent CLE training with a seed-matched ImageNet start and EMA checkpointing."""
import argparse
import os
import copy
import csv
import importlib
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import softmax
import torch
import torch.nn.functional as F

from cle_study import FAMILIES, DATA, SEEDS, infer, loader, score, setup, sha256, write_json
from threshold_study import BASE_VIEWS, VIEWS, bank

IMAGENET = Path(os.environ.get("GEM_IMAGENET_WEIGHTS", "weights/convnext_tiny_1k_224_ema.pth"))


def imagenet_model(family):
    if family=="tiny":
        from models.Convnext import convnext_tiny as factory
    else:
        module,name,_=FAMILIES[family]
        factory=getattr(importlib.import_module("models.optimize."+module),name)
    model=factory(num_classes=3)
    payload=torch.load(IMAGENET,map_location="cpu",weights_only=True)
    original=payload.get("model",payload)
    dst=model.state_dict()
    converted={}
    for key,tensor in original.items():
        if key.startswith("head."):
            continue
        if family=="gem" and key.startswith("downsample_layers.0.0."):
            target=key.replace(".0.0.",".0.0.conv.")
            if key.endswith("weight"):
                pad=tensor.new_zeros(tensor.shape[0],1,*tensor.shape[-2:])
                tensor=torch.cat([tensor,pad],dim=1)
            converted[target]=tensor
        elif family=="sf" and key.startswith(("stages.2.","stages.3.")) and ".dwconv." in key:
            converted[key.replace(".dwconv.",".dwconv.base_conv.")]=tensor
        elif family=="ef" and key.startswith(("stages.2.","stages.3.")) and ".pwconv" in key:
            prefix,tail=key.rsplit(".",1)
            if tail=="bias":
                converted[prefix+".p.bias"]=tensor
            else:
                rank=dst[prefix+".q.weight"].shape[0]
                # An oversampled approximation avoids a full dense SVD per block.
                u,s,v=torch.svd_lowrank(tensor.float().cuda(),q=min(rank+24,min(tensor.shape)),niter=3)
                converted[prefix+".p.weight"]=(u[:,:rank]*s[None,:rank]).cpu()
                converted[prefix+".q.weight"]=v[:,:rank].T.contiguous().cpu()
        elif family=="ef" and key.startswith("stages.3.") and ".dwconv." in key:
            base=key.rsplit(".",1)[0]
            if key.endswith(".bias"):
                converted[base+".flt_bias"]=tensor
            else:
                collapsed=tensor.squeeze(1)
                groups=dst[base+".flt"].shape[0]
                shared=collapsed.reshape(groups,-1,*collapsed.shape[-2:]).mean(1)
                shifted=torch.roll(shared,(-3,-3),(-2,-1))
                converted[base+".flt"]=torch.view_as_real(torch.fft.rfft2(shifted))
        else:
            converted[key]=tensor
    mismatch=model.load_state_dict(converted,strict=False)
    allowed=("head.","msf2_")
    missing=[k for k in mismatch.missing_keys
             if not k.startswith(allowed) and not (family=="sf" and ".dwconv." in k)]
    if missing or mismatch.unexpected_keys:
        raise ValueError(f"Unexpected ImageNet load differences: {missing}/{mismatch.unexpected_keys}")
    return model,mismatch.missing_keys


def modify(model,family,seed):
    if family=="gem":
        from gem_concordance import Concordance

        return Concordance(model,"concordance").cuda(),{}
    if family=="sf":
        from sf_steerable_haar import SteerableWT

        for stage in model.stages[2:]:
            for block in stage:
                block.dwconv=SteerableWT(block.dwconv,"shared").cuda()
        return model,{}
    from ef_rank_budget import resolve

    payload=torch.load(IMAGENET,map_location="cpu",weights_only=True)
    dense=payload.get("model",payload)
    ranks,stats=resolve(model,seed,dense)
    return model,{"ranks":ranks,"surrogate":stats}


def reinstate(model,family,metadata):
    if family=="gem":
        from gem_concordance import Concordance

        return Concordance(model,"concordance").cuda()
    if family=="sf":
        from sf_steerable_haar import SteerableWT

        for stage in model.stages[2:]:
            for block in stage:
                block.dwconv=SteerableWT(block.dwconv,"shared").cuda()
        return model
    from ef_rank_budget import with_shapes

    return with_shapes(model,metadata["ranks"])



def perturb(x,recipe):
    if recipe=="balanced_mix":
        contrast=.83+.34*torch.rand((len(x),1,1,1),device=x.device)
        centered=x-x.mean((-2,-1),keepdim=True)
        return x+centered*(contrast-1)
    amplitude=.12*torch.randn((len(x),1,1,1),device=x.device).clamp(-1.5,1.5)
    blurred=F.avg_pool2d(x,5,stride=1,padding=2,count_include_pad=False)
    return x+amplitude*(x-blurred)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family",choices=(*FAMILIES,"tiny"),required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--recipe",choices=("balanced_mix","detail_ema"),default="balanced_mix")
    p.add_argument("--modified",action="store_true")
    p.add_argument("--epochs",type=int,default=48)
    p.add_argument("--patience",type=int,default=15)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.family=="tiny" and a.modified:
        p.error("the plain ConvNeXt reference has no architecture intervention")
    setup(a.seed)
    torch.set_float32_matmul_precision("high")
    a.out.mkdir(parents=True,exist_ok=True)
    model,missing=imagenet_model(a.family)
    model=model.cuda()
    details={}
    if a.modified:
        model,details=modify(model,a.family,a.seed)
    ema=copy.deepcopy(model).eval().requires_grad_(False)
    # WTConv callables point at their immediate module's frozen filters after deepcopy.
    live=[p for p in model.parameters() if p.requires_grad]
    average=[ep for lp,ep in zip(model.parameters(),ema.parameters(),strict=True) if lp.requires_grad]
    train=loader("train",a.seed,48,3)
    val=loader("val",a.seed,56,2)
    masses=np.bincount(train.dataset.labels).astype(float)**(-.25)
    weights=torch.tensor(masses/masses.mean(),device="cuda",dtype=torch.float32)
    opt=torch.optim.AdamW(live,lr=1.15e-4,weight_decay=.05)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs,eta_min=5e-6)
    best=(-1.,-float("inf")); selected=0
    target=a.out/"best.pth"
    with (a.out/"history.csv").open("w",newline="") as handle:
        w=csv.writer(handle,lineterminator="\n");w.writerow(("epoch","train_loss","val_macro_f1","val_nll"))
        for epoch in range(1,a.epochs+1):
            model.train()
            total=0.
            for x,y in train:
                x,y=x.cuda(non_blocking=True),y.cuda(non_blocking=True)
                x=perturb(x,a.recipe)
                mix=a.recipe=="balanced_mix" and np.random.random()<.22
                if mix:
                    lam=float(np.random.beta(.22,.22))
                    perm=torch.randperm(len(y),device="cuda")
                    batch=x*lam+x[perm]*(1-lam)
                else:
                    batch=x
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    z=model(batch)
                    loss=F.cross_entropy(z,y,weight=weights,label_smoothing=.035)
                    if mix:
                        loss=lam*loss+(1-lam)*F.cross_entropy(z,y[perm],weight=weights,label_smoothing=.035)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(live,3.)
                opt.step()
                decay=.90 if epoch<3 else .985
                with torch.no_grad():
                    torch._foreach_lerp_(average,live,1-decay)
                total+=float(loss.detach())*len(y)
            sched.step()
            z=infer(ema,val)[:,0]
            q=softmax(z.astype(np.float64),axis=1)
            labels=val.dataset.labels
            vf=score(labels,q)["macro_f1"]
            nll=float(-np.log(q[np.arange(len(labels)),labels].clip(1e-11)).mean())
            w.writerow((epoch,total/len(train.dataset),vf,nll));handle.flush()
            print(a.family,a.seed,epoch,vf,nll,flush=True)
            if (vf,-nll)>best:
                best,selected=(vf,-nll),epoch
                torch.save(ema.state_dict(),target)
            if epoch-selected>=a.patience:
                break
    ema.load_state_dict(torch.load(target,map_location="cpu",weights_only=True))
    for split in ("val","test"):
        z,y,paths=bank(ema,a.seed,split,VIEWS[:BASE_VIEWS])
        np.savez_compressed(a.out/f"{split}.npz",logits=z,labels=y,paths=paths,views=VIEWS[:BASE_VIEWS])
    write_json(a.out/"source.json",{"seed":a.seed,"family":a.family,"recipe":a.recipe,
        "imagenet":str(IMAGENET),"imagenet_sha256":sha256(IMAGENET),"expected_new_parameters":missing,
        "dataset":str(DATA),"selected_epoch":selected,"checkpoint":str(target),"checkpoint_sha256":sha256(target),
        "modified":a.modified,"details":details,
        "git":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()})


if __name__=="__main__":
    main()
