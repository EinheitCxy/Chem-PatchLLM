# Chem-PatchLLM 修改记录

## 2026-03-19: Step 0 初始化

### 项目骨架
- 创建 `src/`, `scripts/`, `data/`, `outputs/`, `tests/` 目录
- 更新 `pyproject.toml`：添加 rdkit, pandas, numpy, matplotlib, seaborn, tqdm 依赖
- 创建 `src/__init__.py`

### 核心模块
- `scripts/prepare_data.py` — ZINC250K 数据下载 + canonical 化 + 过滤
- `scripts/byte_stats.py` — byte 频率分布、bigram 热力图、条件熵分布
- `src/boundary_annotator.py` — SMILES 语法角色解析 + BRICS/官能团边界标注
- `src/patching_strategies.py` — Fixed-4/8, Syntax-aware, Chemistry-rule 四种分块策略
- `scripts/visualize_boundaries.py` — 单分子多策略边界对比 + 批量统计
- `src/ngram_entropy.py` — byte-level N-gram 条件熵模型 + entropy-driven 边界

### 测试
- `tests/test_boundary_annotator.py`

## 2026-03-19: Step 1 BLT Baseline 代码

### 新增模块
- `src/smiles_dataloader.py` — SMILES → BLT Batch 格式（byte 编码、static/byte patching、train/val split、mini-batch 迭代）
- `scripts/train_baseline.py` — BLT baseline 训练脚本（byte / static 两种模式，命令行参数，checkpoint，训练曲线）
- `scripts/eval_baseline.py` — 评估脚本（val loss/bpc/ppl + 神经模型 entropy profile + 化学边界对齐度分析）
- `todo.md` — 完整研究路线 Step 0-5

### 测试
- `tests/test_smiles_dataloader.py` — 17 个测试全部通过

### 说明
代码在本地完成，训练需要在远程 GPU 机器上执行（依赖 BLT + torch + xformers）。

## 2026-03-21: 添加 APE 策略 + 清理 Fixed-K

### 变更
- `src/patching_strategies.py` — 删除 `fixed_boundary_mask`，新增 `ape_boundary_mask`（APE 正则切分）
- `scripts/visualize_boundaries.py` — 策略列表替换 Fixed-4/8 为 APE
- `tests/test_boundary_annotator.py` — 新增 6 个 APE 测试（25 tests 全部通过）
- 重新生成 `outputs/` 所有图表和 `strategy_metrics.txt`

### APE 结果
- APE 与 Syntax 指标完全一致（F1=0.3545），说明 APE 正则等价于语法 token 边界
- Entropy 仍为最优（F1=0.3749），优于文献方法 APE

## 2026-03-21: 添加 SPE + 删除 Syntax

### 变更
- `src/patching_strategies.py` — 新增 `spe_boundary_mask`（SMILES Pair Encoding，使用 ChEMBL 预训练词表）
- 删除 `syntax_aware_boundary_mask`（与 APE 完全等价）
- `scripts/visualize_boundaries.py` — 策略列表加入 SPE，移除 Syntax
- `tests/test_boundary_annotator.py` — 新增 4 个 SPE 测试（46 tests 全部通过）
- 安装 SmilesPE 依赖，下载 `data/SPE_ChEMBL.txt` 预训练词表

### SPE 结果
- SPE 在 F1（0.4234）和 IoU（0.2779）上成为最优
- SPE Precision 高（0.43）但 Recall 低（0.45）；Entropy Recall 高（0.69）但 Precision 低（0.26）
- 两者互补：SPE 切分保守准确，Entropy 覆盖广泛
