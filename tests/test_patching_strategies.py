"""
patching_strategies 单元测试
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.patching_strategies import (
    ape_boundary_mask,
    spe_boundary_mask,
    boundary_metrics,
    evaluate_strategy,
)


# ── APE Tests ──────────────────────────────────────────────


class TestAPEBoundaryMask:
    """APE (Atom Pair Encoding) 正则边界测试"""

    def test_length(self):
        mask = ape_boundary_mask("CCO")
        assert len(mask) == len("CCO")

    def test_simple_atoms(self):
        """CCO → 每个字符都是独立 token，全部为边界"""
        mask = ape_boundary_mask("CCO")
        assert mask == [True, True, True]

    def test_multichar_atom(self):
        """Cl 是一个 token，Br 是一个 token"""
        mask = ape_boundary_mask("ClBr")
        assert mask == [True, False, True, False]

    def test_bracket_atom(self):
        """[NH2] 是一个 token"""
        mask = ape_boundary_mask("[NH2]CC")
        assert mask[0] is True   # [ 开始
        assert mask[1] is False  # N 在 bracket 内
        assert mask[5] is True   # 第一个 C
        assert mask[6] is True   # 第二个 C

    def test_ring_and_branch(self):
        """c1ccccc1 — 每个字符都是独立 token"""
        mask = ape_boundary_mask("c1ccccc1")
        assert all(mask)

    def test_empty(self):
        assert ape_boundary_mask("") == []


# ── SPE Tests ──────────────────────────────────────────────


class TestSPEBoundaryMask:
    """SPE (SMILES Pair Encoding) 子结构边界测试"""

    def test_length(self):
        smi = "CC(=O)Oc1ccccc1C(=O)O"
        mask = spe_boundary_mask(smi)
        assert len(mask) == len(smi)

    def test_first_position_is_boundary(self):
        mask = spe_boundary_mask("CCO")
        assert mask[0] is True

    def test_fewer_boundaries_than_ape(self):
        """SPE 合并子结构后，边界数应 <= APE 边界数"""
        smi = "CC(=O)Oc1ccccc1C(=O)O"
        spe_count = sum(spe_boundary_mask(smi))
        ape_count = sum(ape_boundary_mask(smi))
        assert spe_count <= ape_count

    def test_empty(self):
        assert spe_boundary_mask("") == []


# ── Boundary Metrics Tests ─────────────────────────────────


class TestBoundaryMetrics:
    """boundary_metrics 计算测试"""

    def test_perfect_match(self):
        pred = [True, False, True, False]
        gold = [True, False, True, False]
        m = boundary_metrics(pred, gold)
        assert m["precision"] == 1.0
        assert m["recall"] == 1.0
        assert m["f1"] == 1.0
        assert m["iou"] == 1.0

    def test_no_overlap(self):
        pred = [True, False, False, False]
        gold = [False, False, False, True]
        m = boundary_metrics(pred, gold)
        assert m["precision"] == 0.0
        assert m["recall"] == 0.0
        assert m["f1"] == 0.0
        assert m["iou"] == 0.0

    def test_partial_overlap(self):
        pred = [True, True, False, False]
        gold = [True, False, True, False]
        m = boundary_metrics(pred, gold)
        assert m["tp"] == 1
        assert m["fp"] == 1
        assert m["fn"] == 1
        assert m["precision"] == 0.5
        assert m["recall"] == 0.5

    def test_all_false(self):
        pred = [False, False]
        gold = [False, False]
        m = boundary_metrics(pred, gold)
        assert m["precision"] == 0.0
        assert m["f1"] == 0.0


# ── Evaluate Strategy Tests ────────────────────────────────


class TestEvaluateStrategy:
    """evaluate_strategy macro-average 测试"""

    def test_basic(self):
        smiles_list = ["CCO", "c1ccccc1"]
        m = evaluate_strategy(smiles_list, ape_boundary_mask)
        assert "precision" in m
        assert "recall" in m
        assert "f1" in m
        assert "iou" in m
        assert all(0 <= m[k] <= 1 for k in ["precision", "recall", "f1", "iou"])

    def test_empty_list(self):
        m = evaluate_strategy([], ape_boundary_mask)
        assert m["f1"] == 0
