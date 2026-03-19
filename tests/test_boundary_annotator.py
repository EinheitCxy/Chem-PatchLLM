"""
boundary_annotator 单元测试
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.boundary_annotator import (
    SyntaxRole,
    parse_syntax_roles,
    syntax_role_per_byte,
    syntax_boundary_mask,
    brics_boundary_mask,
    functional_group_boundary_mask,
    combined_chemistry_boundary_mask,
)


class TestParseSyntaxRoles:
    """测试 SMILES 语法角色解析"""

    def test_simple_organic(self):
        """简单有机分子 CC=O"""
        spans = parse_syntax_roles("CC=O")
        roles = [s.role for s in spans]
        assert SyntaxRole.ATOM_ORGANIC in roles
        assert SyntaxRole.BOND in roles

    def test_bracket_atom(self):
        """bracket atom [NH2]"""
        spans = parse_syntax_roles("[NH2]")
        roles = [s.role for s in spans]
        assert roles[0] == SyntaxRole.BRACKET_OPEN
        assert roles[-1] == SyntaxRole.BRACKET_CLOSE

    def test_ring_closure(self):
        """环结构 C1CCCCC1"""
        spans = parse_syntax_roles("C1CCCCC1")
        roles = [s.role for s in spans]
        assert SyntaxRole.RING_CLOSURE in roles

    def test_branch(self):
        """分支 CC(=O)O"""
        spans = parse_syntax_roles("CC(=O)O")
        roles = [s.role for s in spans]
        assert SyntaxRole.BRANCH_OPEN in roles
        assert SyntaxRole.BRANCH_CLOSE in roles

    def test_aromatic(self):
        """芳香环 c1ccccc1"""
        spans = parse_syntax_roles("c1ccccc1")
        roles = [s.role for s in spans]
        assert SyntaxRole.ATOM_AROMATIC in roles

    def test_chirality(self):
        """手性 [C@@H]"""
        spans = parse_syntax_roles("[C@@H]")
        roles = [s.role for s in spans]
        assert SyntaxRole.CHIRALITY in roles

    def test_charge(self):
        """电荷 [NH3+]"""
        spans = parse_syntax_roles("[NH3+]")
        roles = [s.role for s in spans]
        assert SyntaxRole.CHARGE in roles

    def test_two_char_atom(self):
        """双字符原子 Br, Cl"""
        spans = parse_syntax_roles("BrCCCl")
        # Br 应该是一个 span，长度 2
        br_spans = [s for s in spans if s.end - s.start == 2 and s.role == SyntaxRole.ATOM_ORGANIC]
        assert len(br_spans) >= 1

    def test_coverage(self):
        """确保所有字符都被覆盖"""
        smiles = "CC(=O)Oc1ccccc1C(=O)[O-]"
        roles = syntax_role_per_byte(smiles)
        assert len(roles) == len(smiles)

    def test_percent_ring(self):
        """%XX 环编号"""
        spans = parse_syntax_roles("C%10CC%10")
        ring_spans = [s for s in spans if s.role == SyntaxRole.RING_CLOSURE]
        assert len(ring_spans) >= 2


class TestSyntaxBoundaryMask:
    def test_basic(self):
        mask = syntax_boundary_mask("CC=O")
        assert len(mask) == 4
        assert mask[0] is True  # 第一个 C

    def test_bracket_atom_single_boundary(self):
        """bracket atom 整体只有一个边界"""
        mask = syntax_boundary_mask("[NH2]CC")
        # [NH2] 只在 [ 处有边界
        assert mask[0] is True
        # ] 处不应该有边界
        assert mask[4] is False


class TestBricsBoundary:
    def test_aspirin(self):
        """阿司匹林应该有 BRICS 切割点"""
        smi = "CC(=O)Oc1ccccc1C(=O)O"
        mask = brics_boundary_mask(smi)
        assert len(mask) == len(smi)
        # 应该至少有一些 True
        assert any(mask)

    def test_simple_molecule(self):
        """简单分子可能没有 BRICS 切割点"""
        smi = "CCCC"
        mask = brics_boundary_mask(smi)
        assert len(mask) == len(smi)

    def test_invalid_smiles(self):
        """无效 SMILES 返回全 False"""
        mask = brics_boundary_mask("INVALID")
        assert all(not b for b in mask)


class TestFunctionalGroupBoundary:
    def test_hydroxyl(self):
        """含羟基的分子"""
        smi = "CCO"
        mask = functional_group_boundary_mask(smi)
        assert len(mask) == len(smi)

    def test_carboxyl(self):
        """含羧基的分子"""
        smi = "CC(=O)O"
        mask = functional_group_boundary_mask(smi)
        assert len(mask) == len(smi)


class TestCombinedBoundary:
    def test_combined(self):
        """合并边界应该是 BRICS 和官能团的并集"""
        smi = "CC(=O)Oc1ccccc1C(=O)O"
        combined = combined_chemistry_boundary_mask(smi)
        brics = brics_boundary_mask(smi)
        fg = functional_group_boundary_mask(smi)
        assert len(combined) == len(smi)
        for i in range(len(smi)):
            assert combined[i] == (brics[i] or fg[i])

    def test_empty(self):
        """空字符串"""
        assert combined_chemistry_boundary_mask("") == []
