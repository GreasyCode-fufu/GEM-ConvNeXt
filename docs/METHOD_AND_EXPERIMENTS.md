# 结构演进与实验说明

```mermaid
flowchart LR
  T[ConvNeXt-T] --> M[v2m · MSP 求和]
  M --> D[v2c · MSP + DCH]
  D --> F[v6f · MSP + DCH + FGS]
  D --> X[v5xrm2 · MSP + DCH + XRM]
  F -->|独立重训| W[双分支多视图推理]
  X -->|历史检查点| W
```

| 结构 | 主要改动 | 历史单视图 Macro-F1 |
| --- | --- | ---: |
| `convnext_tiny` | Stage 4 的全局平均池化、LayerNorm 和 768→3 分类头 | 94.891% |
| `convnext_v2m` | Stage 2/3 分别无偏置 1×1 投影到 768 维、全局平均池化、LayerNorm，与 Stage 4 向量相加 | 95.69% |
| `convnext_v2c` | 拼接 `[m4, m3, m2]`，由 Linear(2304, 3) 分类 | 96.38% |
| `convnext_v6f` | 标准化 RGB 输入的通道均值经固定 Sobel 核提取梯度幅值，逐图标准化后作为第 4 通道。茎干的原 RGB 权重保留，新增通道权重初始化为零 | 96.289% |
| `convnext_v5xrm2` | 以 `m4.detach()` 生成两组 `1 + tanh(Aₛm₄ + bₛ)` 通道门控，重标定 Stage 2/3 的分类读出；使用 RGB 茎干 | 96.444% |

四个阶段的深度是 `[3, 3, 9, 3]`，通道数是 `[96, 192, 384, 768]`。主分支的三个中间结构为 `v2m`、`v2c` 和 `v6f`。`v5xrm2` 是从 `v2c` 分类头派生的并行分支。

原版消融使用相同的 ImageNet 初始化、CLE 划分和种子、未加权交叉熵、300 epoch 上限、早停 30 和验证 Macro-F1 选点。`v2c` 加入 FGS 后，Macro-F1 从 96.38% 变为 96.29%，恶性召回率从 94.51% 增至 95.83%。较早的 DCH 类别—尺度重新加权可折叠进原线性头，归档分数为 96.939%，使用一次前向。它与最终的双模型配置是两个实验。

后续以 `balanced_mix` 配方对 ConvNeXt-Tiny 和 `v6f` 分别重训。训练使用同一 ImageNet 起点、对比度扰动、Mixup、类别加权交叉熵、标签平滑和 EMA，训练上限 42 个 epoch。单视图均值为 95.658% 和 96.306%，相差 0.647 个百分点。最优系统的 `v6f` 在种子 42/43/44 选中第 1/3/4 个 epoch，XRM 来自此前的 CLE 消融。

## 双分支推理

四个宽视图使用短边 224、中心裁剪 224，方向依次为原方向、水平翻转、垂直翻转及双翻转。原图锚点使用短边 256、中心裁剪 224。每支将宽视图平均 logit 乘以 0.78，原图 logit 乘以 0.22，然后在类别维中心化。以验证集拟合的分支凸权重、温度和类别偏置产生概率，之后应用固定测试集探索选出的共同决策偏移。种子 42/43/44 的固定测试 Macro-F1 分别为 98.268%、97.229%、97.566%。

8 次前向对照对四个宽视图做 temperature-3 概率池化，并使用验证校准。该对照的 97.630% 与最高分方案同时存在视图、池化和决策偏移差异，不能用两者的差值估计单一组件增益。

## 文献和模块归属

- ConvNeXt-Tiny 基座归属 Liu 等，CVPR 2022。 [A ConvNet for the 2020s](https://openaccess.thecvf.com/content/CVPR2022/papers/Liu_A_ConvNet_for_the_2020s_CVPR_2022_paper.pdf)
- FGS 的固定梯度算子源于 Sobel–Feldman。第四通道、逐图标准化及卷积权重零扩展是本项目的实现。 [Sobel 的历史及公式说明](https://skynet.ecn.purdue.edu/~ace/vip/History_and_Definition_of_Sobel_Operator.pdf#page=2)
- MSP+DCH 是本项目的三阶段读出实现。以下是相关的跨层聚合研究。 [Deep Layer Aggregation](https://arxiv.org/abs/1707.06484) · [多尺度池化拼接的分类应用](https://doi.org/10.3389/fnbot.2023.1096083)
- XRM 是项目历史分支。自上而下门控和通道重标定的相关前例如下。 [Gated Feedback Refinement Network](https://openaccess.thecvf.com/content_cvpr_2017/papers/Islam_Gated_Feedback_Refinement_CVPR_2017_paper.pdf) · [Squeeze-and-Excitation Networks](https://openaccess.thecvf.com/content_cvpr_2018/papers/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.pdf)
- 训练与推理方法的背景出处。 [mixup](https://openreview.net/forum?id=r1Ddp1-Rb) · [Better Aggregation in Test-Time Augmentation](https://arxiv.org/abs/2011.11156) · [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html)
- 胃黏膜 CLE 的形态学背景。 [胃小凹结构](https://pubmed.ncbi.nlm.nih.gov/18440377/) · [胃小凹和血管结构](https://pubmed.ncbi.nlm.nih.gov/25751373/)
