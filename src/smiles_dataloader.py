"""
SMILES 数据加载器

将 SMILES 文本转换为 BLT 所需的 Batch 格式：
- x: 输入 byte 序列 (encoded with OFFSET=4)
- y: 目标 byte 序列 (x 右移一位)
- patch_lengths: 每个 patch 的长度
- mask: padding mask

支持 byte mode (patch_size=1) 和 static mode (固定 patch_size)。
"""

import math
from pathlib import Path

import numpy as np

# BLT 常量
OFFSET = 4
EOS_ID = 2
BOS_ID = 1
PAD_ID = 0
VOCAB_SIZE = 260  # 256 bytes + 4 special tokens


def smiles_to_bytes(smiles: str) -> list[int]:
    """SMILES → BLT byte 编码 (每个 ASCII char + OFFSET)"""
    return [BOS_ID] + [b + OFFSET for b in smiles.encode("utf-8")] + [EOS_ID]


def load_smiles(path: str | Path) -> list[str]:
    """加载 SMILES 文件"""
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def train_val_split(
    smiles_list: list[str], val_ratio: float = 0.1, seed: int = 42
) -> tuple[list[str], list[str]]:
    """按比例划分 train/val"""
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(smiles_list))
    val_size = int(len(smiles_list) * val_ratio)
    val_idx = set(indices[:val_size].tolist())
    train = [s for i, s in enumerate(smiles_list) if i not in val_idx]
    val = [s for i, s in enumerate(smiles_list) if i in val_idx]
    return train, val


def compute_patch_lengths_static(seq_len: int, patch_size: int) -> list[int]:
    """静态分块：固定 patch_size，最后一个 patch 取余"""
    n_full = seq_len // patch_size
    remainder = seq_len % patch_size
    lengths = [patch_size] * n_full
    if remainder > 0:
        lengths.append(remainder)
    return lengths


def compute_patch_lengths_byte(seq_len: int) -> list[int]:
    """Byte mode：每个 byte 一个 patch"""
    return [1] * seq_len


def build_batch(
    smiles_list: list[str],
    max_seq_len: int = 512,
    patch_size: int = 4,
    mode: str = "static",
) -> dict:
    """
    构造一个 batch。

    Args:
        smiles_list: 一批 SMILES 字符串
        max_seq_len: 最大序列长度（byte 级别，含 BOS/EOS）
        patch_size: patch 大小（mode="static" 时使用）
        mode: "byte" 或 "static"

    Returns:
        dict with keys: x, y, mask, patch_lengths (all numpy arrays)
    """
    batch_size = len(smiles_list)

    # 编码并截断
    all_tokens = []
    for smi in smiles_list:
        tokens = smiles_to_bytes(smi)
        if len(tokens) > max_seq_len:
            tokens = tokens[:max_seq_len]
        all_tokens.append(tokens)

    # 找到 batch 内最大长度，用于 padding
    max_len = max(len(t) for t in all_tokens)
    # 对齐到 patch_size（static 模式需要）
    if mode == "static" and max_len % patch_size != 0:
        max_len = math.ceil(max_len / patch_size) * patch_size

    # 构造 x, y, mask
    x = np.full((batch_size, max_len), PAD_ID, dtype=np.int64)
    y = np.full((batch_size, max_len), PAD_ID, dtype=np.int64)
    mask = np.zeros((batch_size, max_len), dtype=np.float32)

    for i, tokens in enumerate(all_tokens):
        seq_len = len(tokens)
        x[i, :seq_len] = tokens
        # y 是 x 右移一位（next-token prediction）
        if seq_len > 1:
            y[i, : seq_len - 1] = tokens[1:]
        # mask 标记有效位置（不含最后一个 token 的 y 位置）
        mask[i, : seq_len - 1] = 1.0

    # 构造 patch_lengths
    all_patch_lengths = []
    for i in range(batch_size):
        if mode == "byte":
            pl = compute_patch_lengths_byte(max_len)
        else:
            pl = compute_patch_lengths_static(max_len, patch_size)
        all_patch_lengths.append(pl)

    # padding patch_lengths 到相同长度
    max_patches = max(len(pl) for pl in all_patch_lengths)
    patch_lengths = np.zeros((batch_size, max_patches), dtype=np.int64)
    for i, pl in enumerate(all_patch_lengths):
        patch_lengths[i, : len(pl)] = pl

    return {
        "x": x,
        "y": y,
        "mask": mask,
        "patch_lengths": patch_lengths,
    }


class SmilesDataLoader:
    """
    SMILES mini-batch 迭代器。
    每次 yield 一个 dict(x, y, mask, patch_lengths)。
    """

    def __init__(
        self,
        smiles_list: list[str],
        batch_size: int = 32,
        max_seq_len: int = 512,
        patch_size: int = 4,
        mode: str = "static",
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.smiles_list = smiles_list
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.patch_size = patch_size
        self.mode = mode
        self.shuffle = shuffle
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return math.ceil(len(self.smiles_list) / self.batch_size)

    def __iter__(self):
        indices = np.arange(len(self.smiles_list))
        if self.shuffle:
            self.rng.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            batch_smiles = [self.smiles_list[i] for i in batch_idx]
            yield build_batch(
                batch_smiles,
                max_seq_len=self.max_seq_len,
                patch_size=self.patch_size,
                mode=self.mode,
            )
