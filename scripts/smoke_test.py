"""
CPU smoke test for the current ChemPatchLLM mainline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dynamic_blt import ChemPatchLLM
from src.entropy_model import collate_entropy_batch
from src.experiment_config import load_experiment_config
from src.smiles_dataloader import BOS_ID, EOS_ID, load_smiles, smiles_to_bytes, train_val_split


DATA_FILE = PROJECT_ROOT / "data" / "zinc250k_canonical.txt"


def test_encoding():
    tokens = smiles_to_bytes("CCO")
    assert tokens[0] == BOS_ID
    assert tokens[-1] == EOS_ID
    assert tokens[1:-1] == [ord("C"), ord("C"), ord("O")]
    print(f"  encoding ok: {tokens}")


def test_train_val_split(smiles_list: list[str]):
    train, val = train_val_split(smiles_list, val_ratio=0.1, seed=42)
    assert len(train) + len(val) == len(smiles_list)
    print(f"  split ok: train={len(train)} val={len(val)}")


def test_entropy_collate(smiles_list: list[str]):
    batch = collate_entropy_batch(smiles_list[:4], max_seq_len=32)
    assert batch is not None
    x, y, mask = batch
    assert x.shape == y.shape == mask.shape
    print(f"  entropy collate ok: shape={tuple(x.shape)}")


def test_model_forward():
    config = load_experiment_config(PROJECT_ROOT / "config" / "blt_1stage_L.yaml")
    config.model.max_seq_len = 32
    model = ChemPatchLLM(config.model)
    x = torch.tensor(
        [
            [BOS_ID, ord("C"), ord("C"), ord("O"), EOS_ID, 0],
            [BOS_ID, ord("N"), ord("C"), ord("l"), EOS_ID, 0],
        ],
        dtype=torch.long,
    )
    logits = model(x, padding_mask=x.eq(0))
    assert logits.shape == (2, 6, config.model.vocab_size)
    print(f"  model forward ok: logits={tuple(logits.shape)}")


def main():
    print("=" * 50)
    print("Chem-PatchLLM smoke test")
    print("=" * 50)

    smiles = load_smiles(DATA_FILE)[:32]
    print(f"loaded {len(smiles)} samples from {DATA_FILE}")

    test_encoding()
    test_train_val_split(smiles)
    test_entropy_collate(smiles)
    test_model_forward()

    print("=" * 50)
    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
