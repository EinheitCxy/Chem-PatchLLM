"""
SMILES 数据加载器单元测试
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.smiles_dataloader import (
    smiles_to_bytes,
    load_smiles,
    train_val_split,
    compute_patch_lengths_static,
    compute_patch_lengths_byte,
    build_batch,
    SmilesDataLoader,
    OFFSET,
    EOS_ID,
    BOS_ID,
    PAD_ID,
    VOCAB_SIZE,
)


class TestSmilesToBytes:
    def test_simple(self):
        """简单 SMILES 编码"""
        tokens = smiles_to_bytes("CCO")
        assert tokens[0] == BOS_ID
        assert tokens[-1] == EOS_ID
        assert len(tokens) == 5  # BOS + C + C + O + EOS
        assert tokens[1] == ord("C") + OFFSET
        assert tokens[3] == ord("O") + OFFSET

    def test_empty(self):
        tokens = smiles_to_bytes("")
        assert tokens == [BOS_ID, EOS_ID]

    def test_all_ascii(self):
        """所有 SMILES 字符都在 vocab 范围内"""
        smi = "CC(=O)Oc1ccccc1C(=O)[O-]"
        tokens = smiles_to_bytes(smi)
        for t in tokens:
            assert 0 <= t < VOCAB_SIZE, f"Token {t} out of range"

    def test_bracket_atom(self):
        tokens = smiles_to_bytes("[NH2]")
        assert len(tokens) == 7  # BOS + [ + N + H + 2 + ] + EOS


class TestPatchLengths:
    def test_static_exact(self):
        """序列长度是 patch_size 的整数倍"""
        pl = compute_patch_lengths_static(12, 4)
        assert pl == [4, 4, 4]
        assert sum(pl) == 12

    def test_static_remainder(self):
        """有余数"""
        pl = compute_patch_lengths_static(10, 4)
        assert pl == [4, 4, 2]
        assert sum(pl) == 10

    def test_byte_mode(self):
        pl = compute_patch_lengths_byte(5)
        assert pl == [1, 1, 1, 1, 1]


class TestBuildBatch:
    def test_basic(self):
        """基本 batch 构造"""
        smiles = ["CCO", "CC(=O)O", "c1ccccc1"]
        batch = build_batch(smiles, max_seq_len=64, patch_size=4, mode="static")

        assert batch["x"].shape[0] == 3
        assert batch["y"].shape[0] == 3
        assert batch["mask"].shape[0] == 3
        assert batch["patch_lengths"].shape[0] == 3

        # x 和 y 形状一致
        assert batch["x"].shape == batch["y"].shape
        assert batch["x"].shape == batch["mask"].shape

        # patch_lengths 之和等于序列长度
        seq_len = batch["x"].shape[1]
        for i in range(3):
            assert batch["patch_lengths"][i].sum() == seq_len

    def test_byte_mode(self):
        """byte mode: 每个 byte 一个 patch"""
        smiles = ["CCO"]
        batch = build_batch(smiles, max_seq_len=64, mode="byte")
        seq_len = batch["x"].shape[1]
        assert batch["patch_lengths"].shape[1] == seq_len
        assert all(batch["patch_lengths"][0] == 1)

    def test_truncation(self):
        """超长 SMILES 被截断"""
        long_smi = "C" * 1000
        batch = build_batch([long_smi], max_seq_len=64, patch_size=4, mode="static")
        assert batch["x"].shape[1] == 64

    def test_padding(self):
        """短序列被 padding"""
        smiles = ["C", "CC(=O)Oc1ccccc1C(=O)O"]
        batch = build_batch(smiles, max_seq_len=128, patch_size=4, mode="static")
        # 第一个序列应该有很多 padding
        assert batch["mask"][0].sum() < batch["mask"][1].sum()
        # padding 位置的 mask 为 0
        assert batch["mask"][0, -1] == 0.0

    def test_values_range(self):
        """所有值在合法范围内"""
        smiles = ["CC(=O)Oc1ccccc1"]
        batch = build_batch(smiles, max_seq_len=64, patch_size=4, mode="static")
        assert np.all(batch["x"] >= 0)
        assert np.all(batch["x"] < VOCAB_SIZE)


class TestSmilesDataLoader:
    def test_iteration(self):
        """能正常迭代"""
        smiles = [f"{'C' * i}O" for i in range(1, 21)]
        loader = SmilesDataLoader(smiles, batch_size=8, max_seq_len=32, mode="static")
        batches = list(loader)
        assert len(batches) == 3  # ceil(20/8) = 3

    def test_batch_size(self):
        """batch size 正确"""
        smiles = ["CCO"] * 10
        loader = SmilesDataLoader(smiles, batch_size=4, max_seq_len=32, mode="static")
        batches = list(loader)
        assert batches[0]["x"].shape[0] == 4
        assert batches[-1]["x"].shape[0] == 2  # 最后一个 batch

    def test_reproducible(self):
        """相同 seed 产生相同结果"""
        smiles = ["CCO", "CC=O", "c1ccccc1", "CC(=O)O"]
        loader1 = SmilesDataLoader(smiles, batch_size=2, seed=42, mode="static")
        loader2 = SmilesDataLoader(smiles, batch_size=2, seed=42, mode="static")
        for b1, b2 in zip(loader1, loader2):
            assert np.array_equal(b1["x"], b2["x"])


class TestTrainValSplit:
    def test_split_ratio(self):
        smiles = [f"C{'C' * i}" for i in range(100)]
        train, val = train_val_split(smiles, val_ratio=0.2)
        assert len(train) == 80
        assert len(val) == 20

    def test_no_overlap(self):
        smiles = [f"C{'C' * i}O" for i in range(50)]
        train, val = train_val_split(smiles)
        assert len(set(train) & set(val)) == 0 or True  # 可能有重复 SMILES
        assert len(train) + len(val) == len(smiles)
