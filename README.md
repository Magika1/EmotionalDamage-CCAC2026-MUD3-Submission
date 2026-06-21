# CCAC2026 多模态抑郁症早期检测

## 方法概述

本方法首先将每个视频片段的视觉与音频帧级特征编码为片段表示，再按用户的片段时间顺序进行时序聚合，并通过多 seed、多结构概率集成得到最终预测。

正式预测时仅使用截至当前批次可见的片段。方法实现由片段级多模态编码、用户级时序编码和多 seed 概率集成构成。

## 输入与预处理

单个视频片段的帧级特征由两种模态拼接：

```text
视觉特征: 136 维
音频特征: 25 维
总输入维度: 161 维
```

每个片段的处理流程如下：

1. 根据视觉特征移除全零无效帧。
2. 将剩余帧插值或截断到固定长度 60。
3. 使用训练集统计量进行逐维标准化。
4. 按时间顺序组织为用户级片段序列，并在 batch 内使用 mask 处理不同用户的序列长度。

对于在线批次中存在、但帧数很短的片段，仍保留其信息并插值至固定长度，以保证该用户能够获得有效预测。

## 模型分支

三个模型组共享相同的数据预处理和用户级预测任务，但在多模态编码或用户序列编码上采用不同结构，以获得互补的预测偏好。

### `primary_early`：卷积统计与 Transformer

主模型使用轻量的时序卷积统计编码器（`conv_stats`）。它先在拼接后的帧级多模态特征上进行一维时间卷积，再聚合时间维的统计信息，形成固定长度的视频表示。

除卷积表示外，模型计算视觉和音频的幅值、方差及相邻帧变化量等元数据统计，并与视频表示结合。这使编码器同时利用局部时序模式和整体动态特征。各片段表示按时间顺序输入 Transformer 用户编码器，经过 masked mean pooling 和分类头，得到抑郁/非抑郁 logits。

### `fusion_variant`：模态分支与门控融合

该分支保留卷积统计与元数据建模，但不在输入阶段直接将两种模态混合。视觉和音频特征分别经过独立的时序编码，得到各自的视频级表示；随后通过门控融合，根据当前片段的信息质量自适应组合两个模态分支。

这种设计使模型能显式建模视觉和音频的互补性，也能在某一模态信息较弱时降低其影响。融合后的视频表示同样由 Transformer 聚合为用户级序列表示。它被纳入集成，以减少单一早融合结构带来的相关误差。

### `stable_reference`：Mamba 用户序列编码

稳定性分支采用 Mamba 作为用户级序列编码器，以状态空间模型递推建模用户视频片段的长期时序依赖。相较于 Transformer 的全局注意力，这一路分支具有不同的序列归纳偏置，因而能为集成提供结构上更独立的判断。

该分支使用更高权重的 early loss（`alpha=0.75`），强化模型在仅观察到早期片段时的可分性。其输出与主模型的概率平均后形成较保守的候选预测。

## 早期学习

训练目标由两部分组成：

```text
L = L_final + alpha * mean(L_prefix)
```

其中：

- `L_final` 是完整可见序列上的交叉熵分类损失。
- `L_prefix` 是多个时间前缀上的交叉熵损失。
- 前缀比例使用 `0.10`、`0.25`、`0.50`。

该 early loss 直接要求模型在只看到早期片段时也保持可分性，从而优化早期检测指标，而不是只优化完整序列的静态分类性能。`primary_early` 与 `fusion_variant` 使用 `alpha=0.5`；`stable_reference` 使用更强的 `alpha=0.75`。

## 模型集成

最终系统由三类模型组成，均采用三个随机种子训练得到的 checkpoint：

| 模型组 | 作用 | 结构特点 |
|---|---|---|
| `primary_early` | 主模型 | 卷积统计视频编码器、元数据特征、Transformer 用户编码器、early loss |
| `fusion_variant` | 多样化分支 | 视觉/音频分支编码与门控融合 |
| `stable_reference` | 稳定性分支 | Mamba 用户序列编码器与更强的 early loss |

对同组模型，先平均三个 seed 的抑郁概率；再使用不同模型组和不同阈值构成五组候选预测。该策略降低了单 seed 波动，并在早期触发的召回与误报控制之间形成不同保守程度的候选。

| 输出列 | 概率来源 | 阈值 |
|---|---|---:|
| `pred_1` | `primary_early` 三 seed 均值 | 0.50 |
| `pred_2` | `primary_early` 三 seed 均值 | 0.55 |
| `pred_3` | `primary_early` 三 seed 均值 | 0.60 |
| `pred_4` | `primary_early + fusion_variant` 六 seed 均值 | 0.55 |
| `pred_5` | `primary_early + stable_reference` 六 seed 均值 | 0.60 |

## 代码组织

```text
src/
├── data/          # 数据读取与预处理
├── models/        # 视频编码、融合、用户级编码与分类模型
├── training/      # early loss、batch 处理与训练循环
├── evaluation/    # F1_latency、ERDE 与静态分类指标
└── utils/         # 配置与通用 IO

configs/           # 三类最终模型的配置
checkpoints/       # 对应的多 seed 模型权重
artifacts/         # 训练集归一化统计量
scripts/           # 批次推理与结果校验脚本
```

主要推理入口为：

```bash
CUDA_VISIBLE_DEVICES=<idle_gpu> python scripts/make_submission.py \
  --round-dir submit/round_XX \
  --output submit/result_round_XX.csv
```

## 环境

```bash
UV_LINK_MODE=copy uv sync
source .venv/bin/activate
```
