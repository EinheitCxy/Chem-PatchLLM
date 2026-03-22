"""
ngram_entropy 单元测试
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.ngram_entropy import ByteNgramModel


class TestByteNgramModel:
    """ByteNgramModel 基础测试"""

    def setup_method(self):
        self.model = ByteNgramModel(n=3)
        self.smiles = ["CCO", "c1ccccc1", "CC(=O)O", "CCCC", "c1ccc(O)cc1"]
        self.model.train(self.smiles)

    def test_train_stats(self):
        stats = self.model.get_stats()
        assert "unique_contexts" in stats
        assert "total_ngrams" in stats
        assert stats["unique_contexts"] > 0
        assert stats["total_ngrams"] > 0

    def test_entropy_profile_length(self):
        for smi in self.smiles:
            profile = self.model.entropy_profile(smi)
            assert len(profile) == len(smi)

    def test_entropy_profile_non_negative(self):
        profile = self.model.entropy_profile("CCO")
        assert all(v >= 0 for v in profile)

    def test_boundary_mask_length(self):
        mask = self.model.entropy_boundary_mask("CCO", threshold=1.0)
        assert len(mask) == len("CCO")
        assert all(isinstance(v, bool) for v in mask)

    def test_high_threshold_fewer_boundaries(self):
        smi = "CC(=O)Oc1ccccc1"
        low = sum(self.model.entropy_boundary_mask(smi, threshold=0.1))
        high = sum(self.model.entropy_boundary_mask(smi, threshold=5.0))
        assert high <= low

    def test_empty_smiles(self):
        profile = self.model.entropy_profile("")
        assert profile == []
        mask = self.model.entropy_boundary_mask("", threshold=1.0)
        assert mask == []
