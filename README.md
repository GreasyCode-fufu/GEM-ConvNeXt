# GEM-ConvNeXt

胃黏膜共聚焦激光显微内镜（CLE）图像三分类的代码和实验归档。仓库包含 ConvNeXt-Tiny 基线、原版 GEM 消融链，以及 `GEM-ConvNeXt-copy` 的最高分双分支系统。

最终系统融合独立重训的 `convnext_v6f`（FGS + MSP + DCH）与历史 `convnext_v5xrm2`（XRM + MSP + DCH）。每支处理四个宽视野方向与一个原图锚点，随后对两支 logits 融合、校准并应用决策偏移。三种子分别使用各自的两份检查点。

| 配置 | 每图主干前向 | CLE 测试 Macro-F1 |
| --- | ---: | ---: |
| ConvNeXt-Tiny，原版消融协议 | 1 | 94.891% |
| ConvNeXt-Tiny，后续 `balanced_mix` 重训 | 1 | 95.658% |
| GEM `v6f`，同一 `balanced_mix` 协议 | 1 | 96.306% |
| GEM + XRM，四宽视图、验证集校准 | 8 | 97.630% |
| GEM + XRM，宽视图、原图锚点与决策偏移 | 10 | **97.688% ± 0.530 个百分点** |

结果为 seed 42、43、44 的算术均值。最高分配置的共同决策偏移及方案筛选使用过固定 CLE 测试集，97.688% 为探索性系统结果。

完整双分支方案还在 BUSI、CUB、COVID、TCGA、Kvasir 和 LIMUC 上进行了目标域重训与验证集校准。相对各数据集的单视图 ConvNeXt-Tiny，对应 Macro-F1 在五个数据集上提高，在 TCGA 上降低 0.12 个百分点。[泛化实验说明](docs/GENERALIZATION.md) · [逐种子结果](results/generalization_per_seed.csv) · [均值、标准差和配对差](results/generalization_summary.csv)

## 运行推理

安装匹配的 PyTorch 和 torchvision 后执行 `python -m pip install -r requirements.txt`。从 [GitHub Releases](https://github.com/GreasyCode-fufu/GEM-ConvNeXt/releases) 下载所用种子的 `v6f-retrained-seed*.pth` 和 `v5xrm2-seed*.pth`，放入本地 `weights/`。推理脚本会在加载前核对 SHA-256。

```bash
python predict.py --weights-dir weights --seed 42 --image local_image.png
python predict.py --weights-dir weights --seed 42 --split-dir /path/to/cle_ac_v1/test
python predict.py --weights-dir weights --seed 42 --config configs/eight_forward.json --split-dir /path/to/cle_ac_v1/test
```

如需在没有 CLE 数据和权重的环境检查模型构造，可以运行 `python demo.py --cpu`。上述推理和分类训练针对研究评估场景。

## 阅读和复现索引

- [结构、训练、消融和文献出处](docs/METHOD_AND_EXPERIMENTS.md)
- [数据划分、公开范围和原始权重核验](docs/DATA_AND_REPRODUCTION.md)
- [最高分推理配置](configs/winner.json) · [8 次前向对照](configs/eight_forward.json)
- [逐种子完整系统比较](results/system_comparison.csv) · [基线对照](results/plain_convnext_ablation.csv) · [网络和训练消融](results/training_ablation.csv)
- [原版多尺度消融](results/cle_main_results.csv) · [原图复跑汇总](results/winner_replay.json) · [原版单网跨域消融](results/crossdomain_ablation.csv)
- [方法创新性说明与机制验证（Claude 开启、Gemini 接续完成）](claude_analysis_20261215/GEM-ConvNeXt_方法创新性说明.md) · [机制验证数据](claude_analysis_20261215/claude_mechanism_analysis.json) · [交接与完成记录](claude_analysis_20261215/HANDOFF_交接说明.md)

源项目为 GEM-ConvNeXt 发布快照和 GEM-ConvNeXt-copy 的 `a1b074b624c3597e44d02988a520b733fc1ca511`。这里保留与 GEM 相关的模型工厂及训练代码，另提供支持本地路径的推理入口。ConvNeXt 上游许可见 [第三方声明](third_party/ConvNeXt-LICENSE.txt)。
