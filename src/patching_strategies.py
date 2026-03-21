"""
分块策略实现

统一接口：输入 SMILES → 输出 List[bool] boundary mask
- Chemistry-rule: 按 BRICS + 官能团边界切
- BPE-delim: 按 BPE 常见分隔符切（作为 baseline）
- APE: Atom Pair Encoding 正则切分（文献方法）
- SPE: SMILES Pair Encoding 子结构切分（文献方法，需预训练词表）

以及与化学边界的 Precision/Recall/F1/IoU 评估。
"""

import codecs
import re
from pathlib import Path

import numpy as np

from src.boundary_annotator import (
    combined_chemistry_boundary_mask,
)

# APE (Atom Pair Encoding) 正则 — 将 SMILES 拆分为化学有意义的 token
APE_REGEX = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p"
    r"|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)


def ape_boundary_mask(smiles: str) -> list[bool]:
    """APE tokenization: 每个正则匹配 token 的起始位置为边界"""
    mask = [False] * len(smiles)
    for match in APE_REGEX.finditer(smiles):
        mask[match.start()] = True
    return mask


# ── SPE (SMILES Pair Encoding) ────────────────────────────

_SPE_CODES_PATH = Path(__file__).resolve().parent.parent / "data" / "SPE_ChEMBL.txt"
_spe_tokenizer = None


def _get_spe_tokenizer():
    """Lazy-load SPE tokenizer with pre-trained ChEMBL vocabulary."""
    global _spe_tokenizer
    if _spe_tokenizer is None:
        from SmilesPE.tokenizer import SPE_Tokenizer
        spe_vob = codecs.open(str(_SPE_CODES_PATH))
        _spe_tokenizer = SPE_Tokenizer(spe_vob)
    return _spe_tokenizer


def spe_boundary_mask(smiles: str) -> list[bool]:
    """SPE tokenization: 子结构级 token 的起始位置为边界。

    SPE.tokenize() 返回空格分隔的 token 串，每个 token 是 SMILES 子串。
    我们按顺序拼接 token，将每个 token 起始位置标记为 boundary。
    """
    mask = [False] * len(smiles)
    if not smiles:
        return mask

    spe = _get_spe_tokenizer()
    tokens = spe.tokenize(smiles).split(" ")

    pos = 0
    for tok in tokens:
        if pos < len(mask):
            mask[pos] = True
        pos += len(tok)

    return mask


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
