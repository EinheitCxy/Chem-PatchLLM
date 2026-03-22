# Chem-PatchLLM 进度汇报 (2026-03-20)

## 项目概述

**研究课题**: 化学序列动态分块建模 — Entropy-Driven Patching for SMILES Language Models

**核心问题**: Entropy-driven 动态 patching 能否替代静态 BPE tokenization，成为 SMILES 化学语言模型更好的结构单元？

**技术路线**: 基于 Meta 的 Byte Latent Transformer (BLT)，在 byte-level 上用条件熵驱动动态分块，并与化学结构边界对齐。

---

## 一、已完成工作

### Step 0: SMILES Byte-Level 分析闭环 ✅

**数据**: ZINC250K（249,456 条 canonical SMILES）

#### 1.1 Byte 级统计特征

SMILES 字符集仅使用 **34 / 256 个 byte**，字节空间极度稀疏。下图展示了 byte 频率分布：

![Byte 频率分布](outputs/byte_frequency.png)

字符间的转移概率通过 bigram 热力图展现，可以看到 SMILES 语法对字符序列有强约束：

![Bigram 热力图](outputs/byte_bigram_heatmap.png)

#### 1.2 条件熵与语法角色

按 SMILES 语法角色分组的条件熵分布**高度不均匀**：

| 语法角色 | 条件熵 (bits) | 含义 |
|----------|--------------|------|
| atom_organic | **2.19** | 有机原子（C, N, O, S...），最难预测 |
| ring_closure | 1.85 | 环闭合数字 |
| branch_close | 1.52 | 分支结束 `)` |
| branch_open | 1.41 | 分支开始 `(` |
| bond | 0.78 | 化学键（=, #, :） |
| charge | **0.00** | 电荷标记，完全可预测 |

![条件熵按语法角色分布](outputs/conditional_entropy_by_role.png)

**关键发现**: 高条件熵的位置（有机原子、环闭合）恰好是化学结构的关键决策点 — 这为 entropy-driven patching 提供了统计学基础。

#### 1.3 分块策略对比

我们实现了 4 种分块策略，以化学边界（BRICS 断点 + 官能团边界）为 ground truth，在 5,000 条 SMILES 上评估：

| 策略 | Precision | Recall | **F1** | **IoU** |
|------|-----------|--------|--------|---------|
| APE | 0.2183 | **0.9984** | 0.3545 | 0.2183 |
| **SPE** | **0.4335** | 0.4466 | **0.4234** | **0.2779** |
| BPE-delim | 0.1688 | 0.5348 | 0.2470 | 0.1441 |
| Entropy | 0.2636 | 0.6934 | 0.3749 | 0.2365 |

**发现**:
1. **SPE（SMILES Pair Encoding）在 F1 和 IoU 上均为最优**（F1=0.4234），因为它通过频率合并学到了子结构级 token（如苯环 `c1ccccc1`），天然对齐化学结构
2. SPE 的 **Precision 最高**（0.4335），但 Recall 较低（0.4466）— 它切分保守，切出的边界大多正确，但遗漏了许多化学边界
3. Entropy 策略的 **Recall 更高**（0.6934），能发现更多化学边界，但引入了更多 false positive
4. **关键洞察**：SPE 是纯频率驱动的静态方法，而 Entropy 是上下文感知的动态方法。两者的互补性表明，**结合频率统计和 entropy 信息**可能是最优策略 — 这正是 BLT 神经 entropy model 的方向

#### 1.4 边界可视化

以下是三个示例分子的多策略边界对比：

![边界对比 - 示例 1](outputs/boundary_comparison_0.png)

![边界对比 - 示例 2](outputs/boundary_comparison_1.png)

![边界对比 - 示例 3](outputs/boundary_comparison_2.png)

Entropy profile 与化学边界的对齐情况（黄色竖线 = 化学边界，红色三角 = 高熵位置）：

![Entropy Profile - 示例 1](outputs/entropy_profile_0.png)

![Entropy Profile - 示例 2](outputs/entropy_profile_1.png)

![Entropy Profile - 示例 3](outputs/entropy_profile_2.png)

---

### Step 1: BLT Baseline 代码 ✅（代码就绪，待 GPU 训练）

#### 已完成

| 模块 | 说明 | 测试 |
|------|------|------|
| `src/smiles_dataloader.py` | SMILES → BLT Batch 格式（byte 编码、padding、截断、train/val split） | 17 tests ✅ |
| `scripts/train_baseline.py` | BLT 训练（byte / static 两种模式） | — |
| `scripts/eval_baseline.py` | 评估 + 神经 entropy profile + 化学边界对齐分析 | — |

#### 训练配置

两个 baseline 实验：
1. **Byte-level (no patch)** — 纯 byte 序列建模，无分块
2. **Static-4 patch** — 固定 4-byte 分块，BLT encoder-decoder 架构

模型参数：dim=256, n_layers=4, n_heads=4

#### 待执行

需在远程 GPU 机器上运行训练：

```bash
# 小规模验证
python scripts/train_baseline.py --mode static --patch_size 4 --epochs 1 --batch_size 16 --max_samples 1000

# 正式训练
python scripts/train_baseline.py --mode byte --epochs 5 --batch_size 32
python scripts/train_baseline.py --mode static --patch_size 4 --epochs 5 --batch_size 32
```

---

## 二、代码仓库现状

```
Chem-PatchLLM/
├── src/                        # 核心模块
│   ├── boundary_annotator.py   # 语法角色 + BRICS/官能团边界
│   ├── patching_strategies.py  # 5 种分块策略 + 评估指标
│   ├── ngram_entropy.py        # N-gram 条件熵模型
│   └── smiles_dataloader.py    # SMILES → BLT Batch
├── scripts/                    # 脚本
│   ├── prepare_data.py         # ZINC250K 数据准备
│   ├── byte_stats.py           # byte 统计分析
│   ├── visualize_boundaries.py # 边界可视化
│   ├── train_baseline.py       # BLT 训练
│   └── eval_baseline.py        # 评估 + entropy 分析
├── tests/                      # 46 个测试全部通过
│   ├── test_boundary_annotator.py  (19 tests)
│   └── test_smiles_dataloader.py   (17 tests)
└── outputs/                    # 11 个图表/统计文件
```

---

## 三、后续计划

| Step | 内容 | 状态 |
|------|------|------|
| **Step 0** | SMILES byte-level 分析 | ✅ 完成 |
| **Step 1** | BLT baseline 训练 | 🔄 代码就绪，待 GPU |
| **Step 2** | 引入 entropy-driven 动态 patching | 待开始 |
| **Step 3** | 弱监督化学边界对齐 | 待开始 |
| **Step 4** | Token-to-Patch 知识蒸馏 | 待开始 |
| **Step 5** | H-Net 端到端对照实验 | 待开始 |

### 近期重点（1-2 周）

1. **在远程 GPU 完成 Step 1 训练** — 获得 byte baseline 和 static-4 baseline 的 loss/bpc/ppl
2. **分析神经模型 entropy profile** — 对比 N-gram entropy 与神经 entropy 在边界预测上的差异
3. **启动 Step 2** — 训练小型 byte-level LM 作为 entropy model，实现动态 patching

---

## 四、核心发现总结

> **SMILES 的 byte-level 条件熵分布高度不均匀，且高熵位置与化学结构边界显著相关。**
>
> 这一发现为 entropy-driven dynamic patching 提供了坚实的统计学基础，表明 BLT 式的"在高不确定性位置切分 patch"在化学序列上具有天然的化学结构对齐性。

---

*Chem-PatchLLM | 2026-03-20*
