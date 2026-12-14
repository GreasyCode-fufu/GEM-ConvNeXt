# 数据和复现

原始 `cle_ac_v1` 图像作为独立输入。数据划分为 train 2077 张、val 427 张、test 576 张。使用持有者提供的同一固定划分。每个 split 目录按以下类别命名和顺序解释输出。

1. `Benign_lesions`
2. `Malignant_lesions`
3. `body_of_stomach_normal`

仓库提供聚合实验数据，包括逐种子指标及混淆矩阵。原始影像、患者标识、文件名清单和逐病例预测留在原本的数据访问环境。公开代码可用其他同格式图像运行，官方历史指标对应固定 CLE 划分。

## 用归档权重复算测试集

成对下载每个 seed 的两个 Release 权重。`configs/` 写明文件名、SHA-256、分支校准参数和探索性偏移。`predict.py` 校验摘要，按模型工厂严格装载 `state_dict`，并在三类目录上输出混淆矩阵、Macro-F1 和 Accuracy。`--without-exploratory-offset` 可关闭共同决策偏移。`--output` 可在本地写逐图预测 CSV。

## 重训基线和结构对照

原版训练脚本可从 `convnext_tiny`、`convnext_v2m`、`convnext_v2c`、`convnext_v6f` 和 `convnext_v5xrm2` 选取 `--model`。在 CUDA 环境下运行，依次将 `--seed` 设置为 42、43、44。

```bash
python train_cle_fair.py --model convnext_tiny --seed 42 --num_classes 3 --img_size 224 \
  --data-path-train /path/to/cle_ac_v1/train --data-path-val /path/to/cle_ac_v1/val \
  --weights /path/to/convnext_tiny_1k_224_ema.pth --save-dir runs/original-tiny-seed42 \
  --epochs 300 --early-stop 30
```

后续的同配方重训使用下面的命令。将 `--family tiny` 改为 `--family gem` 可重训 `v6f`。如使用 PowerShell，通过 `$env:GEM_DATA_DIR` 和 `$env:GEM_IMAGENET_WEIGHTS` 设置同名环境变量。GEM 初始权重使用上游发布的 ImageNet-1K 文件，已记录 SHA-256 `14f3164e3ea6ac32ab3f574f528ce817696c9176fad4221e0a77a905a7360595`。 [上游 ConvNeXt 权重索引](https://github.com/facebookresearch/ConvNeXt#results-and-pre-trained-models)

```bash
export GEM_DATA_DIR=/path/to/cle_ac_v1
export GEM_IMAGENET_WEIGHTS=/path/to/convnext_tiny_1k_224_ema.pth
python cle_retrain_ema.py --family tiny --recipe balanced_mix --seed 42 --epochs 42 --out runs/tiny-seed42
python cle_retrain_ema.py --family gem --recipe balanced_mix --seed 42 --epochs 42 --out runs/v6f-seed42
```

归档区分原始模型、独立重训和双分支系统。新的训练运行受 PyTorch/CUDA 版本、硬件和数据路径影响，比较历史指标时以已校验的同种子 Release 权重为准。
