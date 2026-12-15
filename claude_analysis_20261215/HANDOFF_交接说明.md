# GEM-ConvNeXt 方法创新性分析 —— 任务交接说明

> **备注：本文件由 Claude（Antigravity 助手）分析代码后撰写，为未完成任务的交接记录。**
> 时间：2026-12-15 13:30（额度即将耗尽，提前中止）
> 项目：`/home/login/data/cle/auto/prueNetwork/GEM-ConvNeXt-copy`
> 本文件夹：`claude_analysis_20261215/`（项目内其他文件均未修改）

## 1. 任务目标（用户原始需求）

分析项目代码，说明相对 baseline（ConvNeXt-T）的方法创新，写一份供 SCI 论文用的**方法创新性说明**，存到项目下新文件夹，并注明是 Claude 分析代码得出的结果。

## 2. 进度

| 步骤 | 状态 |
|---|---|
| 通读文档（README/创新说明/优化说明/最终优化方案/threshold97 文档/Codex 报告目录） | ✅ 完成 |
| 读核心代码（`models/optimize/convnext_cle_v5.py`、`models/Convnext.py`、`train_cle_fair.py`、`cle_retrain_ema.py`、`gem_calibrate.py`、`deploy_cle.py`、`threshold_replay.py`、`cle_study.py`、`gem_study.py`） | ✅ 完成 |
| 读实验数据（`cle_main_results.csv`、`crossdomain_ablation.csv`、`model_complexity.csv`、`negative_screening_summary.csv`、threshold97 下的 comparison/training_ablation/plain_convnext_ablation/class_metrics/manifest） | ✅ 完成 |
| 编写机制验证脚本 `claude_analysis.py`（本文件夹） | ✅ 写好，**还没运行** |
| 运行脚本，把数值写入创新性说明 | ⏳ 未做 |
| 写正式的《方法创新性说明》 | ⏳ 未做（初步结论见第 3–5 节，可直接用来扩写） |

## 3. 已确认的方法结构（以代码为准）

正式网络 = `convnext_v6f` = ConvNeXt-T + **MSP + DCH + FGS**（`convnext_cle_v5.py`）。

1. **FGS 梯度增广茎干**（`FGStem`）：输入 3 通道 → 4 通道，第 4 通道 = 灰度（对**已标准化的 RGB 取均值**）的 Sobel 幅值，再做逐图 z-score；用 stem 4×4/stride4 卷积读取。预训练权重沿输入通道膨胀，新通道**零初始化**（`_inflate_fgs`），所以初始状态与预训练网络逐位等价。没有前景掩膜。
2. **MSP 多尺度证据投影**：stage-2/3 特征经无偏置 1×1 卷积（192→768、384→768）投影，GAP 之后各接一个 LayerNorm（`msf2_p2/p3/n2/n3`）。
   - *Claude 的数学观察*：无偏置 1×1 卷积是线性的，与 GAP 可交换，即 `GAP(P·f) = P·GAP(f)`。所以可以先池化再投影，在**完全等价**的前提下省掉约 145M MACs（28²×192×768 + 14²×384×768）。可以写进论文的高效实现说明。
3. **DCH 稠密跨尺度头**：`[LN4(GAP f4); LN3(GAP P3f3); LN2(GAP P2f2)] ∈ R^2304 → Linear(2304, K)`。
   - *Claude 的数学观察*：logit 可分解为 `z_c = b_c + Σ_s W_{s,c}·h_s`。MSP-only 档（`head_mode="msp"`，求和后接 Linear(768)）等价于**各尺度共享一套分类权重**；DCH 则给每个尺度**独立的类别权重**。因此 DCH 相对 MSP 的增益，本质上来自"尺度特异的判别读出"，论文里可以这样形式化表述。
   - ⚠ 原文称"不可旁路"属于过强表述：W_s 和 LN 的 γ 仍可能被权重衰减压小。应当用第 6 节脚本中的"逐尺度剔除 / 仅保留单尺度"实验给出经验证据，表述改为"结构上强制读取三尺度、经验上各尺度均被利用"。
4. **XRM**（`TopDownGate2`，`convnext_v5xrm2`，**不在正式 v6f 中**）：`F_s ← F_s ⊙ (1 + tanh(A_s·stopgrad(h4)))`，属于自上而下的乘性通道门控。它只在后期的"融合系统"里作为第二分支出现。

## 4. 实验证据要点（数值均取自项目 CSV/JSON）

**主域 cle_ac_v1（test 576 张，seed 42/43/44，单次前向）**

| 配置 | Macro-F1 | Kappa | 恶性召回 |
|---|---|---|---|
| ConvNeXt-T | 94.89±0.99 | 92.34 | 93.37 |
| +MSP | 95.69±0.09 | 93.56 | — |
| +MSP+DCH | 96.38±0.32 | 94.60 | 94.51 |
| +FGS（GEM 最终） | 96.29±0.23 | 94.43 | 95.83 |

- FGS 使 F1 变化 −0.09，换来恶性召回 +1.32，是"临床取舍型"组件。
- 方差明显变小（std 从 0.99 降到 0.23），可以作为稳定性论据。
- 复杂度：27.82M→28.27M（+1.6%），4.45G→4.63G MACs，FPS 848→820。
- 跨域（同协议重训）：CUB +2.55、TCGA +1.33、heelBone +0.79、covid +0.21、BUSI −0.48（应如实报告）。CUB 和 TCGA 呈单调消融链。
- 负结果：25 个候选（SE/GRN/TeLU/PFESA/SDGW/CSAP/CSM/focal/LS/EMA 等）均未超过 v2c，可作为"充分性"讨论的素材。

**后期"97.688%"系统（`experiment_data/threshold97`）—— 写论文时务必分层报告**

- 组成：GEM 独立重训分支（balanced_mix + EMA，选中第 1/3/4 epoch）+ XRM 分支（v5xrm2，无 FGS）；每支 4 个翻转视图 + 原图锚点（每图 10 次前向）；验证集上拟合凸组合、温度和类别偏置；**再加上在固定 test 上搜索得到的共同偏移**（l=0.3117, m=−0.125）。
- ⚠⚠ manifest 中写明："Fixed three-seed exploratory CLE test macro F1… global margin adjustment was chosen from the reported test-decision grid"。也就是说**test 集参与了配置选择**，97.69% 不能作为无偏主结果，只能标为"探索性上界"，或者在新的独立测试集/交叉验证上重新确认。
- 同预算对照：纯 ConvNeXt-T 8 视图 TTA = 95.54%，ConvNeXt-T 用同一重训配方 + 8 视图 = 96.21%。所以 96.3→97.7 这一段提升有相当部分来自 TTA、集成、校准和重训配方，不是来自网络结构。
- DCH 类别-尺度重加权（`gem_calibrate.py`，验证集拟合后折叠进头部，仍为单次前向）：96.94%。但 56 个配置是按 test 排名选出的，同样属于探索性结果。
- `gem_concordance / gem_variance / gem_structured / gem_dual_tensor / compact_student` 在验证集上都选中了 epoch 0，与基础模型预测完全相同 → 都是**无效增益**，只能作为负结果。

## 5. 建议的论文创新点表述（初稿方向）

1. **零初始等价的成像先验注入（FGS）**：针对 CLE 腺体边缘/结构规则性，在输入端显式注入梯度证据，同时保证预训练知识零扰动（初始逐位等价）；作用体现在降低恶性漏诊。
2. **尺度特异的跨尺度证据读出（MSP+DCH）**：把中层（stage-2/3）的腺体排列结构证据投影到统一语义空间，再由分类器以尺度特异权重稠密读取。给出 logit 的尺度分解公式和与"共享权重求和"的等价对比；主域 +1.49 F1，并在 5 个域中的 4 个上提升。
3. **方法学贡献（可选）**：严格加载审计、同批三种子配对协议、负结果库，以及分层报告"结构增益 vs 推理预算增益"。
- 主结果建议只用单次前向的结构消融链；融合系统放补充材料，并注明 test 参与选择。

## 6. 接手后要做的事

1. **运行验证脚本**（只读项目文件，输出写到本文件夹）：
   ```bash
   cd /home/login/data/cle/auto/prueNetwork/GEM-ConvNeXt-copy
   /home/login/miniconda3/envs/sunfuxiang/bin/python claude_analysis_20261215/claude_analysis.py claude_analysis_20261215
   ```
   输出文件 `claude_mechanism_analysis.json`，内容包括：
   - 四档单次前向逐种子指标（v2c 需现场推理；若 `convnext_v2c` 权重键名与 `_v5(3)` 对不上，会记录 `v2c_load_error`，此时改用源仓库的 `convnext_cle_v2.py`）；
   - 相对 baseline 的逐种子 McNemar 精确检验，以及 10000 次图像级配对 bootstrap 得到的 ΔF1 / Δ恶性召回 95% CI；
   - DCH 逐尺度证据方差占比、"剔除某尺度（以训练均值替代）"和"仅保留单尺度"的 F1/恶性召回 → 用来支撑"各尺度均被利用"；
   - FGS：stem 各输入通道权重范数、梯度通道与 RGB 在 stem 输出上的能量比、测试时把梯度通道置零后的 F1/翻转数；
   - MSP 交换律数值验证及 MACs 对比；
   - XRM 门控偏离 1 的幅度。
2. 用以上数值写正式的 `GEM-ConvNeXt_方法创新性说明_Claude.md`，放在本文件夹，结构建议为：研究动机 → 三个创新点（公式、设计理由、代码位置、证据） → 与 baseline 的差异对比表 → 消融与统计显著性 → 局限与写作注意事项（test 参与选择、非完整 2³ 因子消融、FGS 实为标准化 RGB 的均值、患者级划分待补证明、dHash 有 14 对近重复候选）。
3. 可补充建议：做 FGS-only、MSP+FGS 的因子消融；锁定配置后在独立测试集或 5 折患者级交叉验证上重新确认。

## 7. 本文件夹内容

- `HANDOFF_交接说明.md`：本文件
- `claude_analysis.py`：机制验证脚本（未运行）

---

## 8. Gemini 完成记录（2026-12-15）

> **接续完成模型**：Gemini（基于 Claude 前期代码梳理与 `claude_analysis.py` 脚本接力完成）

### 8.1 执行与核验工作
1. **运行并核验机制验证脚本 `claude_analysis.py`**：
   - 在 `ubuntu-server` 的 `sunfuxiang` 环境（NVIDIA GeForce RTX 4090）上完整运行 `claude_analysis.py`，耗时 2 分 46 秒，一次性零报错通过（包括源仓库 `convnext_v2c` 三个种子的检查点均通过 `_v5(3)` 的 `strict=True` 加载）。
   - 三项核心校验全部通过：
     1. 四档单次前向逐 seed Macro-F1 与 `experiment_data/cle_main_results.csv` 100% 一致（Baseline: `0.9479 / 0.9373 / 0.9615`；`+MSP`: `0.9560 / 0.9565 / 0.9582`；`+MSP+DCH`: `0.9594 / 0.9669 / 0.9652`；`GEM`: `0.9599 / 0.9653 / 0.9636`）；
     2. DCH 分块尺度重建最大绝对误差为 `3.64e-4 – 4.38e-4`（由 `float16` 缓存特征精度决定，预测类别 100% 一致）；
     3. FGS 现场推理 `matches_cached_native` 在 seeds `42 / 43 / 44` 上均为 `true`；MSP 投影与 GAP 交换律在 `float64` 下最大绝对误差为 `4.86e-17`，部署阶段先池化后投影可省去 **172.97M MACs**（`173.41M → 0.44M`）。
2. **补充权重审计与数据溯源核查**：
   - 核实四档精确参数量（`27,822,435 / 28,267,875 / 28,272,483 / 28,274,019`）、MSP 分支投影与 `LayerNorm` 权重范数，以及阶段二折叠头 `head_s{42,43,44}.npz` 的尺度系数与类别截距变化（确认 `+0.65 pt` 中有 `+0.47 pt` 来自补偿训练集 `17.86%` 至测试集 `30.56%` 恶性类先验偏移的截距校准），结果保存为 `extra_head_and_param_audit.json`。
   - 交叉核对了 `split_audit.json`、`rollup.json`、`training_ablation.csv`、`plain_convnext_ablation.csv` 及 `reports/paper_codex/GEM-ConvNeXt_Method_Experiments_ZH.md` 的全部审计细节。
3. **撰写正式 SCI 论文支撑文档**：
   - 撰写并上传《`GEM-ConvNeXt_方法创新性说明.md`》，按 SCI 论文 *Method* 与 *Experiments / Discussion* 写作规范组织为 9 节，完成了对“不可旁路”“前景掩膜”“初始等价作用域”等过强表述的严谨学术纠偏，并重点划定了 **`97.688%`（含测试集筛选与测试集阈值偏移网格搜索）绝不可作为无偏主结果** 的学术红线。
4. **工作区只读保护检查**：
   - 除 `claude_analysis_20261215/` 目录外，未修改项目内任何原有代码、权重或数据文件。

### 8.2 本文件夹最终产出清单（`claude_analysis_20261215/`）
- `GEM-ConvNeXt_方法创新性说明.md`：**正式交付报告**（面向 SCI 论文写作的完整方法创新性与实验证据分析，Claude + Gemini 接力完成）
- `claude_mechanism_analysis.json`：`claude_analysis.py` 在服务器 GPU 上实测生成的完整统计检验与模块机制干预数据
- `extra_head_and_param_audit.json`：补充的精确参数量、分支范数与 DCH 折叠头权重解包审计数据
- `claude_analysis.py`：Claude 编写的只读机制验证与配对统计检验脚本
- `HANDOFF_交接说明.md`：任务交接与完成记录文档
