"""
CPU 冒烟测试 — 验证数据加载和 batch 构造的正确性。
不依赖 BLT 或 GPU，纯本地可运行。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.smiles_dataloader import (
    smiles_to_bytes,
    build_batch,
    SmilesDataLoader,
    train_val_split,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    OFFSET,
)

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "zinc250k_canonical.txt"


def load_smiles(path, n=100):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()][:n]


def test_encoding():
    """验证 byte 编码逻辑"""
    smi = "CCO"
    tokens = smiles_to_bytes(smi)
    assert tokens[0] == BOS_ID, f"首位应为 BOS={BOS_ID}, 实际 {tokens[0]}"
    assert tokens[-1] == EOS_ID, f"末位应为 EOS={EOS_ID}, 实际 {tokens[-1]}"
    for i, ch in enumerate(smi):
        expected = ord(ch) + OFFSET
        actual = tokens[i + 1]
        assert actual == expected, f"位置 {i+1}: 期望 {expected}, 实际 {actual}"
    print(f"  编码测试通过: '{smi}' → {tokens}")


def test_batch_shapes(smiles_list):
    """验证两种模式的 batch shape"""
    for mode in ["byte", "static"]:
        batch = build_batch(smiles_list[:8], max_seq_len=256, patch_size=4, mode=mode)
        x, y, mask, pl = batch["x"], batch["y"], batch["mask"], batch["patch_lengths"]

        bs = x.shape[0]
        seq_len = x.shape[1]

        assert x.shape == y.shape == mask.shape, \
            f"[{mode}] x/y/mask shape 不一致: {x.shape} {y.shape} {mask.shape}"
        assert pl.shape[0] == bs, f"[{mode}] patch_lengths batch 维度不匹配"

        if mode == "static":
            # 序列长度应能被 patch_size 整除
            assert seq_len % 4 == 0, f"[{mode}] seq_len={seq_len} 不能被 4 整除"
            # patch_lengths 之和应等于 seq_len
            for i in range(bs):
                total = pl[i].sum()
                assert total == seq_len, \
                    f"[{mode}] 样本 {i}: patch_lengths sum={total} != seq_len={seq_len}"

        print(f"  [{mode}] batch shape: x={x.shape}, pl={pl.shape} ✓")


def test_y_shift():
    """验证 y 是 x 的正确右移"""
    smi = "CC(=O)Oc1ccccc1"
    batch = build_batch([smi], max_seq_len=256, patch_size=4, mode="static")
    x, y, mask = batch["x"], batch["y"], batch["mask"]

    tokens = smiles_to_bytes(smi)
    seq_len = len(tokens)

    # 验证有效位置上 y[i] == x[i+1]（即 y 是 next-token target）
    errors = 0
    for i in range(seq_len - 1):
        if y[0, i] != x[0, i + 1]:
            print(f"  ⚠ 位置 {i}: y={y[0,i]} != x[{i+1}]={x[0,i+1]}")
            errors += 1
    if errors == 0:
        print(f"  y 右移验证通过 (seq_len={seq_len}) ✓")
    else:
        print(f"  ⚠ y 右移有 {errors} 处不一致!")
        return False
    return True


def test_dataloader(smiles_list):
    """验证 DataLoader 迭代"""
    loader = SmilesDataLoader(
        smiles_list[:50], batch_size=16, max_seq_len=128, patch_size=4, mode="static"
    )
    n_batches = 0
    for batch in loader:
        assert "x" in batch and "y" in batch and "mask" in batch and "patch_lengths" in batch
        n_batches += 1
    print(f"  DataLoader: {n_batches} batches (50 samples, bs=16) ✓")


def test_train_val_split(smiles_list):
    """验证 split"""
    train, val = train_val_split(smiles_list, val_ratio=0.1)
    assert len(train) + len(val) == len(smiles_list)
    assert set(train).isdisjoint(set(val))
    print(f"  train/val split: {len(train)}/{len(val)} ✓")


def main():
    print("=" * 50)
    print("Chem-PatchLLM CPU 冒烟测试")
    print("=" * 50)

    print(f"\n加载数据: {DATA_FILE}")
    smiles = load_smiles(DATA_FILE)
    print(f"  加载 {len(smiles)} 条 SMILES")

    print("\n1. Byte 编码测试")
    test_encoding()

    print("\n2. Batch shape 测试")
    test_batch_shapes(smiles)

    print("\n3. y 右移一致性测试")
    ok = test_y_shift()

    print("\n4. DataLoader 测试")
    test_dataloader(smiles)

    print("\n5. Train/Val split 测试")
    test_train_val_split(smiles)

    print("\n" + "=" * 50)
    if ok:
        print("SMOKE TEST PASSED ✅")
    else:
        print("SMOKE TEST FAILED ❌")
        sys.exit(1)


if __name__ == "__main__":
    main()
