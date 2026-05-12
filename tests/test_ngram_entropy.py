"""
ngram_entropy 单元测试
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ngram_entropy import ByteNgramModel


class TestByteNgramModel:
    """测试 ByteNgramModel"""

    def test_train_and_stats(self):
        model = ByteNgramModel(n=3)
        smiles_list = ["CCO", "CCC", "c1ccccc1"]
        model.train(smiles_list)
        stats = model.get_stats()
        assert stats["unique_contexts"] > 0
        assert stats["total_ngrams"] > 0

    def test_entropy_profile_length(self):
        model = ByteNgramModel(n=3)
        model.train(["CCO", "CCC"])
        ent = model.entropy_profile("CCO")
        assert len(ent) == len("CCO")
        assert all(e >= 0 for e in ent)

    def test_entropy_boundary_mask(self):
        model = ByteNgramModel(n=3)
        model.train(["CCO"] * 10)
        mask_high = model.entropy_boundary_mask("CCO", threshold=10.0)
        mask_low = model.entropy_boundary_mask("CCO", threshold=0.1)
        assert sum(mask_high) <= sum(mask_low)

    def test_empty_input(self):
        model = ByteNgramModel(n=3)
        model.train(["CCO"])
        assert model.entropy_profile("") == []
        assert model.entropy_boundary_mask("") == []
