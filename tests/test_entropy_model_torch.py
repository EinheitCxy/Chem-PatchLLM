"""
Torch-backed entropy_model tests.
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.entropy_model import ByteEntropyLM, collate_entropy_batch, compute_smiles_entropy_profile


class TestTorchEntropyModel:
    def test_entropy_profile_matches_smiles_length(self):
        model = ByteEntropyLM(dim=16, n_layers=1, n_heads=4, max_seq_len=16)
        profile = compute_smiles_entropy_profile(model, "CCO", device="cpu")
        assert len(profile) == 3
        assert all(p >= 0 for p in profile)

    def test_forward_accepts_collated_padding_mask(self):
        model = ByteEntropyLM(dim=16, n_layers=1, n_heads=4, max_seq_len=16)
        x, _, _ = collate_entropy_batch(["CCO", "CO"], max_seq_len=16)
        logits = model(x, padding_mask=x.eq(0))
        assert logits.shape[:2] == x.shape
