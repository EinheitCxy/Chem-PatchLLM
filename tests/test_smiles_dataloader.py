"""
SMILES dataloader unit tests for the simplified raw-byte helpers.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.smiles_dataloader import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE, load_smiles, smiles_to_bytes, train_val_split


class TestSmilesToBytes:
    def test_simple(self):
        tokens = smiles_to_bytes("CCO")
        assert tokens[0] == BOS_ID
        assert tokens[-1] == EOS_ID
        assert tokens[1:-1] == [ord("C"), ord("C"), ord("O")]

    def test_empty(self):
        assert smiles_to_bytes("") == [BOS_ID, EOS_ID]

    def test_all_bytes_stay_in_vocab(self):
        tokens = smiles_to_bytes("CC(=O)[O-]")
        assert all(0 <= token < VOCAB_SIZE for token in tokens)

    def test_pad_id_does_not_change_encoding(self):
        tokens = smiles_to_bytes("C")
        assert PAD_ID not in tokens[1:-1]


class TestLoadSmiles:
    def test_strips_blank_lines(self, tmp_path: Path):
        data = tmp_path / "sample.txt"
        data.write_text("CCO\n\nCO\n")
        assert load_smiles(data) == ["CCO", "CO"]


class TestTrainValSplit:
    def test_split_ratio(self):
        smiles = [f"C{'C' * i}" for i in range(100)]
        train, val = train_val_split(smiles, val_ratio=0.2, seed=7)
        assert len(train) == 80
        assert len(val) == 20

    def test_split_is_deterministic(self):
        smiles = [f"C{'C' * i}O" for i in range(50)]
        train1, val1 = train_val_split(smiles, seed=42)
        train2, val2 = train_val_split(smiles, seed=42)
        assert train1 == train2
        assert val1 == val2
