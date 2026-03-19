# Chem-PatchLLM 研究路线 TODO

## Step 0: SMILES Byte-Level 分析闭环 ✅
- [x] 项目骨架搭建
- [x] ZINC250K 数据下载 + canonical 化
- [x] byte 频率分布 / bigram 热力图 / 条件熵分布
- [x] 化学边界标注器（语法角色 + BRICS + 官能团）
- [x] 分块策略（Fixed-4/8, Syntax, Chemistry, BPE-delim）+ 评估指标
- [x] N-gram entropy 模型 + entropy-driven 边界
- [x] 可视化（边界对比图 + entropy profile）
- **结论**: 条件熵分布高度不均匀，Entropy 策略 F1=0.375 最优，核心假设成立

## Step 1: 建立语法层 Baseline 🔄
- [x] 写 todo.md
- [x] SMILES 数据加载器 (`src/smiles_dataloader.py`)
  - SMILES → byte 编码 (ord + OFFSET=4)
  - 构造 BLT Batch(x, y, mask, patch_lengths) 格式
  - train/val split, mini-batch, padding, 截断
- [x] 训练脚本 (`scripts/train_baseline.py`)
  - 两种模式: byte (no-patch) / static (fixed patch)
  - 命令行参数: --mode, --patch_size, --dim, --n_layers, --epochs, --batch_size, --lr
  - 训练循环 + checkpoint + 训练曲线
- [x] 评估脚本 (`scripts/eval_baseline.py`)
  - val loss, bpc, perplexity
  - 提取神经模型 entropy profile
  - 与 N-gram entropy 对比
- [x] 边界分析集成
  - 神经模型 entropy → boundary mask → P/R/F1/IoU vs 化学边界
- [x] 测试 (`tests/test_smiles_dataloader.py`) — 17 个测试全部通过
- [x] 更新 record.md, README.md
- [ ] **远程 GPU 训练**（Rick 执行）
- [ ] **分析训练结果**
- **目标**: 确认 byte-level 建模和 static patch 各自的独立贡献

## Step 2: 引入熵驱动边界
- [ ] 训练 entropy model（小型 byte-level LM）
- [ ] 用 entropy model 输出做动态 patching
- [ ] 比较: static patch vs entropy patch vs chemistry-rule patch
- [ ] 重点分析: patch 平均长度、高熵位置分布、边界与化学结构重合度
- **目标**: 验证 entropy-driven patching 优于 static patching

## Step 3: 加入弱监督边界对齐
- [ ] bracket atom 完整性约束
- [ ] 官能团边界辅助 loss
- [ ] BRICS 断点软标签
- **目标**: 从"只学字符串统计"推向"更接近化学结构"

## Step 4: Token-to-Patch 蒸馏
- [ ] 教师模型（token-level ChemLLM）产生 hidden states
- [ ] token hidden states → byte 位置投影 → patch pooling
- [ ] 用 pooled teacher 表示监督 patch embedding
- **目标**: 利用已有 token-level 知识提升 patch 表示质量

## Step 5: H-Net 端到端对照
- [ ] 适配 H-Net 动态分块到 SMILES
- [ ] 比较: 端到端学习边界 vs 显式 entropy 边界
- [ ] 分析: 边界稳定性、训练难度
- **目标**: 回答"端到端学边界是否优于显式 entropy"
