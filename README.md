# Chem-PatchLLM

化学序列动态分块建模研究项目。核心问题：entropy-driven 动态 patching 能否替代静态 BPE tokenization，成为 SMILES 化学语言模型更好的结构单元？

## 当前状态

Step 0 已完成，Step 1 代码已就绪（需远程 GPU 训练）。

## 项目结构

```text
Chem-PatchLLM/
├── src/
│   ├── __init__.py
│   ├── boundary_annotator.py   # SMILES 语法角色解析 + BRICS/官能团边界标注
│   ├── patching_strategies.py  # Fixed/Syntax/Chemistry/BPE-delim/Entropy 分块策略
│   ├── ngram_entropy.py        # Byte-level N-gram 条件熵模型
│   └── smiles_dataloader.py    # SMILES → BLT Batch 数据加载器
├── scripts/
│   ├── prepare_data.py         # ZINC250K 下载 + canonical 化
│   ├── byte_stats.py           # byte 频率/bigram/条件熵统计
│   ├── visualize_boundaries.py # 边界对比图 + entropy profile + 批量指标
│   ├── train_baseline.py       # BLT baseline 训练（byte / static 模式）
│   └── eval_baseline.py        # 评估 + 神经 entropy profile + 化学边界对齐
├── tests/
│   ├── test_boundary_annotator.py
│   └── test_smiles_dataloader.py
├── data/                       # ZINC250K 数据
├── outputs/                    # 图表、统计、checkpoints
├── plan.md                     # 研究计划
├── todo.md                     # 完整研究路线 Step 0-5
└── record.md                   # 修改记录
```

## 快速开始

```bash
# 安装依赖
uv sync

# 下载并预处理 ZINC250K
uv run python scripts/prepare_data.py

# byte 级统计分析（频率分布、bigram 热力图、条件熵）
uv run python scripts/byte_stats.py

# 边界对比可视化 + 批量统计
uv run python scripts/visualize_boundaries.py

# 运行测试
uv run python -m pytest tests/ -v
```

## Step 0 关键发现

### Byte 级统计
- SMILES 仅使用 34/256 个 byte，字节空间极度稀疏
- 条件熵分布高度不均匀：`atom_organic` (2.19) >> `charge` (0.00)
- 高熵位置：有机原子 > 环闭合 > 分支闭合 > 分支开启

### 分块策略对比（vs 化学边界，5000 条 SMILES）

| Strategy  | Precision | Recall | F1     | IoU    |
|-----------|-----------|--------|--------|--------|
| Fixed-4   | 0.2029    | 0.2730 | 0.2274 | 0.1324 |
| Fixed-8   | 0.1549    | 0.1114 | 0.1260 | 0.0726 |
| Syntax    | 0.2183    | 0.9984 | 0.3545 | 0.2183 |
| BPE-delim | 0.1688    | 0.5348 | 0.2470 | 0.1441 |
| Entropy   | 0.2636    | 0.6934 | 0.3749 | 0.2365 |

Entropy 策略在 F1 和 IoU 上均为最优，验证了"高熵位置与化学边界相关"的核心假设。

## Step 1: BLT Baseline 训练（远程 GPU）

### 环境准备

```bash
# 1. 安装 BLT 依赖
pip install torch xformers
cd /path/to/blt && pip install -e .

# 2. 确保 Chem-PatchLLM 和 blt 在同级目录
#    nyush/
#    ├── Chem-PatchLLM/
#    └── blt/

# 3. 准备数据（如果远程机器没有）
cd /path/to/Chem-PatchLLM
python scripts/prepare_data.py
```

### 训练命令

```bash
cd /path/to/Chem-PatchLLM

# Baseline 1: byte-level no-patch
python scripts/train_baseline.py --mode byte --epochs 5 --batch_size 32 --dim 256 --n_layers 4

# Baseline 2: BLT + static-4 patch
python scripts/train_baseline.py --mode static --patch_size 4 --epochs 5 --batch_size 32 --dim 256 --n_layers 4

# 小规模快速验证（先跑这个确认没报错）
python scripts/train_baseline.py --mode static --patch_size 4 --epochs 1 --batch_size 16 --max_samples 1000
```

### 评估命令

```bash
# 评估 byte baseline
python scripts/eval_baseline.py --checkpoint outputs/checkpoints/byte_ps1_d256_l4_best.pt

# 评估 static baseline
python scripts/eval_baseline.py --checkpoint outputs/checkpoints/static_ps4_d256_l4_best.pt
```

## 文档

- [plan.md](./plan.md) — 研究框架、假设、实验设计
- [AGENTS.md](./AGENTS.md) — 仓库协作规范、开发命令与测试约定
- [record.md](./record.md) — 修改记录
