"""
patching_strategies 单元测试
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.patching_strategies import (
    ape_boundary_mask,
    bpe_delim_boundary_mask,
    boundary_metrics,
    evaluate_strategy,
)
from src.boundary_annotator import combined_chemistry_boundary_mask


class TestBoundaryMetrics:
    """测试 boundary_metrics 函数"""

    def test_perfect_match(self):
        pred = [True, False, True, False]
        gold = [True, False, True, False]
        m = boundary_metrics(pred, gold)
        assert m["precision"] == 1.0
        assert m["recall"] == 1.0
        assert m["f1"] == 1.0
        assert m["iou"] == 1.0

    def test_no_match(self):
        pred = [True, False, False, False]
        gold = [False, True, True, True]
        m = boundary_metrics(pred, gold)
        assert m["precision"] == 0.0
        assert m["recall"] == 0.0
        assert m["f1"] == 0.0
        assert m["iou"] == 0.0

    def test_partial_match(self):
        pred = [True, True, False, False]
        gold = [True, False, True, False]
        m = boundary_metrics(pred, gold)
        assert m["tp"] == 1
        assert m["fp"] == 1
        assert m["fn"] == 1
        assert m["precision"] == 0.5
        assert m["recall"] == 0.5


class TestEvaluateStrategy:
    """测试 evaluate_strategy 函数"""

    def test_small_sample(self):
        smiles_list = ["CCO", "c1ccccc1", "CC(C)C"]
        m = evaluate_strategy(smiles_list, ape_boundary_mask)
        assert "precision" in m
        assert "recall" in m
        assert "f1" in m
        assert "iou" in m
        assert 0 <= m["f1"] <= 1
