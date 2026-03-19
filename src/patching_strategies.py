"""
分块策略实现

四种策略，统一接口：输入 SMILES → 输出 List[bool] boundary mask
- Fixed-K: 每 K 个字节切一次
- Syntax-aware: 按 SMILES 语法 token 边界切
- Chemistry-rule: 按 BRICS + 官能团边界切
- BPE-delim: 按 BPE 常见分隔符切（作为 baseline）

以及与化学边界的 Precision/Recall/F1/IoU 评估。
"""

import numpy as np

from src.boundary_annotator import (
    combined_chemistry_boundary_mask,
    syntax_boundary_mask,
)


def fixed_boundary_mask(smiles: str, k: int = 4) -> list[bool]:
    """每 k 个字节切一次"""
    n = len(smiles)
    return [i % k == 0 for i in range(n)]


def syntax_aware_boundary_mask(smiles: str) -> list[bool]:
    """按 SMILES 语法 token 边界切分"""
    return syntax_boundary_mask(smiles)


def chemistry_rule_boundary_mask(smiles: str) -> list[bool]:
    """按化学规则（BRICS + 官能团）边界切分"""
    return combined_chemistry_boundary_mask(smiles)


# BPE 常见分隔符（SMILES 中的特殊字符）
BPE_DELIM_CHARS = set("()[]=#/-\\+.%@")


def bpe_delim_boundary_mask(smiles: str) -> list[bool]:
    """在 BPE 常见分隔符位置切分（简单 baseline）"""
    mask = [False] * len(smiles)
    if len(smiles) > 0:
        mask[0] = True
    for i in range(1, len(smiles)):
        if smiles[i] in BPE_DELIM_CHARS or smiles[i - 1] in BPE_DELIM_CHARS:
            mask[i] = True
    return mask


# ── 评估指标 ──────────────────────────────────────────────


def boundary_metrics(pred: list[bool], gold: list[bool]) -> dict[str, float]:
    """
    计算 boundary mask 的 Precision / Recall / F1 / IoU。
    pred, gold 长度必须相同。
    """
    assert len(pred) == len(gold), f"长度不匹配: {len(pred)} vs {len(gold)}"
    p = np.array(pred, dtype=bool)
    g = np.array(gold, dtype=bool)

    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate_strategy(
    smiles_list: list[str],
    strategy_fn,
    gold_fn=combined_chemistry_boundary_mask,
) -> dict[str, float]:
    """
    在一批 SMILES 上评估某个分块策略与化学边界的对齐度。
    返回 macro-averaged metrics。
    """
    all_metrics = []
    for smi in smiles_list:
        pred = strategy_fn(smi)
        gold = gold_fn(smi)
        if len(pred) != len(gold) or len(pred) == 0:
            continue
        m = boundary_metrics(pred, gold)
        all_metrics.append(m)

    if not all_metrics:
        return {"precision": 0, "recall": 0, "f1": 0, "iou": 0}

    avg = {}
    for key in ["precision", "recall", "f1", "iou"]:
        avg[key] = float(np.mean([m[key] for m in all_metrics]))
    return avg
