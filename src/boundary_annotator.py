"""
SMILES 化学边界标注器

提供三层边界标注：
1. 语法角色解析（atom, bond, ring_closure, branch, charge, chirality）
2. BRICS fragment 边界
3. 官能团边界（SMARTS）

统一输出 List[bool] boundary mask，True 表示该位置是某个片段的起始位置。
"""

from enum import Enum
from typing import NamedTuple

from rdkit import Chem
from rdkit.Chem import BRICS


class SyntaxRole(Enum):
    """SMILES 字符的语法角色"""
    ATOM_ORGANIC = "atom_organic"       # B, C, N, O, P, S, F, I
    ATOM_AROMATIC = "atom_aromatic"     # b, c, n, o, p, s
    BRACKET_OPEN = "bracket_open"       # [
    BRACKET_CLOSE = "bracket_close"     # ]
    BRACKET_CONTENT = "bracket_content" # bracket 内部的内容（H, 数字, +, -, @等）
    BOND = "bond"                       # -, =, #, :, /, backslash
    RING_CLOSURE = "ring_closure"       # 数字 0-9, %XX
    BRANCH_OPEN = "branch_open"        # (
    BRANCH_CLOSE = "branch_close"      # )
    CHARGE = "charge"                   # +, - (bracket 内)
    CHIRALITY = "chirality"             # @, @@
    DIGIT = "digit"                     # 数字（ring closure 上下文）
    OTHER = "other"


class TokenSpan(NamedTuple):
    """一个语法 token 的 byte 范围"""
    start: int
    end: int  # exclusive
    role: SyntaxRole


# 有机子集原子（单字符可直接出现在 SMILES 中）
ORGANIC_SUBSET = set("BCNOPSFIbcnops")
# 两字符有机原子
TWO_CHAR_ORGANIC = {"Br", "Cl"}
BOND_CHARS = set("-=#:/\\")
DIGIT_CHARS = set("0123456789")


def parse_syntax_roles(smiles: str) -> list[TokenSpan]:
    """
    将 SMILES 字符串解析为语法 token 序列。
    返回 TokenSpan 列表，覆盖 SMILES 的每个字符位置。
    """
    spans = []
    i = 0
    n = len(smiles)

    while i < n:
        ch = smiles[i]

        if ch == "[":
            # 找到匹配的 ]
            j = i + 1
            while j < n and smiles[j] != "]":
                j += 1
            if j < n:
                j += 1  # include ]
            # bracket 整体作为一个 atom，但内部细分
            spans.append(TokenSpan(i, i + 1, SyntaxRole.BRACKET_OPEN))
            # 解析 bracket 内部
            k = i + 1
            while k < j - 1:
                bch = smiles[k]
                if bch == "@":
                    if k + 1 < j - 1 and smiles[k + 1] == "@":
                        spans.append(TokenSpan(k, k + 2, SyntaxRole.CHIRALITY))
                        k += 2
                    else:
                        spans.append(TokenSpan(k, k + 1, SyntaxRole.CHIRALITY))
                        k += 1
                elif bch in "+-":
                    # charge: 可能后跟数字
                    end = k + 1
                    while end < j - 1 and smiles[end] in DIGIT_CHARS:
                        end += 1
                    # 也可能是连续的 +/- 如 ++
                    while end < j - 1 and smiles[end] == bch:
                        end += 1
                    spans.append(TokenSpan(k, end, SyntaxRole.CHARGE))
                    k = end
                else:
                    spans.append(TokenSpan(k, k + 1, SyntaxRole.BRACKET_CONTENT))
                    k += 1
            if j - 1 > i:
                spans.append(TokenSpan(j - 1, j, SyntaxRole.BRACKET_CLOSE))
            i = j

        elif ch == "(":
            spans.append(TokenSpan(i, i + 1, SyntaxRole.BRANCH_OPEN))
            i += 1

        elif ch == ")":
            spans.append(TokenSpan(i, i + 1, SyntaxRole.BRANCH_CLOSE))
            i += 1

        elif ch in BOND_CHARS:
            spans.append(TokenSpan(i, i + 1, SyntaxRole.BOND))
            i += 1

        elif ch == "%":
            # %XX ring closure
            end = i + 3 if i + 2 < n else n
            spans.append(TokenSpan(i, end, SyntaxRole.RING_CLOSURE))
            i = end

        elif ch in DIGIT_CHARS:
            spans.append(TokenSpan(i, i + 1, SyntaxRole.RING_CLOSURE))
            i += 1

        elif i + 1 < n and smiles[i:i + 2] in TWO_CHAR_ORGANIC:
            spans.append(TokenSpan(i, i + 2, SyntaxRole.ATOM_ORGANIC))
            i += 2

        elif ch in ORGANIC_SUBSET:
            role = SyntaxRole.ATOM_AROMATIC if ch.islower() else SyntaxRole.ATOM_ORGANIC
            spans.append(TokenSpan(i, i + 1, role))
            i += 1

        else:
            spans.append(TokenSpan(i, i + 1, SyntaxRole.OTHER))
            i += 1

    return spans


def syntax_role_per_byte(smiles: str) -> list[SyntaxRole]:
    """返回每个字节位置的语法角色"""
    spans = parse_syntax_roles(smiles)
    roles = [SyntaxRole.OTHER] * len(smiles)
    for span in spans:
        for k in range(span.start, min(span.end, len(smiles))):
            roles[k] = span.role
    return roles


def syntax_boundary_mask(smiles: str) -> list[bool]:
    """
    语法感知边界：每个语法 token 的起始位置为 True。
    例如 bracket atom [NH2] 整体是一个 token，只在 [ 处标 True。
    """
    spans = parse_syntax_roles(smiles)
    mask = [False] * len(smiles)
    for span in spans:
        # 对于 bracket atom，将整个 bracket 视为一个 atom token
        if span.role in (SyntaxRole.BRACKET_CONTENT, SyntaxRole.CHARGE,
                         SyntaxRole.CHIRALITY, SyntaxRole.BRACKET_CLOSE):
            continue
        if span.start < len(mask):
            mask[span.start] = True
    return mask


def brics_boundary_mask(smiles: str) -> list[bool]:
    """
    BRICS fragment 边界标注。
    在 BRICS 切割点对应的 SMILES 字符位置标记 True。
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [False] * len(smiles)

    # 获取 BRICS 切割键
    try:
        bonds = BRICS.FindBRICSBonds(mol)
    except Exception:
        return [False] * len(smiles)

    # 收集切割键涉及的原子索引
    cut_atoms = set()
    for (a1, a2), _ in bonds:
        cut_atoms.add(a1)
        cut_atoms.add(a2)

    if not cut_atoms:
        return [False] * len(smiles)

    # 将原子索引映射到 SMILES 字符位置
    # 使用 RDKit 的 atom map
    mask = [False] * len(smiles)
    canonical = Chem.MolToSmiles(mol, canonical=True)

    # 重新解析以获取原子位置映射
    mol2 = Chem.MolFromSmiles(canonical)
    if mol2 is None:
        return mask

    # 如果输入已经是 canonical，直接用
    if canonical == smiles:
        for atom in mol2.GetAtoms():
            if atom.GetIdx() in cut_atoms:
                # 通过 GetPropsAsDict 获取 SMILES 中的位置不可靠
                # 改用语法解析来定位原子
                pass

    # 用 BRICSDecompose 获取 fragment，再通过子结构匹配定位边界
    try:
        frags = BRICS.BRICSDecompose(mol)
    except Exception:
        return mask

    if len(frags) <= 1:
        return mask

    # 使用 fragment 匹配来标注边界
    # 简化策略：在 SMILES 中找到每个 fragment 的起始位置
    # 但 fragment SMILES 包含 dummy atoms，不能直接匹配

    # 最终策略：用 GetSubstructMatch 找到 fragment 原子，
    # 然后在 SMILES 字符串中定位这些原子的起始字符位置
    # 使用语法解析获取原子位置
    spans = parse_syntax_roles(smiles)
    atom_spans = []
    for span in spans:
        if span.role in (SyntaxRole.ATOM_ORGANIC, SyntaxRole.ATOM_AROMATIC,
                         SyntaxRole.BRACKET_OPEN):
            atom_spans.append(span)

    # atom_spans[i] 对应 mol 中第 i 个原子的 SMILES 起始位置
    # 注意：canonical SMILES 的原子顺序和 mol 的原子索引可能不一致
    # 需要通过重新解析获取映射
    mol_reparse = Chem.MolFromSmiles(smiles)
    if mol_reparse is None:
        return mask

    # 使用 RDKit 的 output order
    output_order = list(
        mol_reparse.GetPropsAsDict().get("_smilesAtomOutputOrder", range(mol_reparse.GetNumAtoms()))
    )

    # 如果 output_order 可用，atom_spans[i] 对应 output_order[i] 号原子
    for i, atom_idx in enumerate(output_order):
        if atom_idx in cut_atoms and i < len(atom_spans):
            pos = atom_spans[i].start
            if pos < len(mask):
                mask[pos] = True

    return mask


# 常见官能团 SMARTS 定义
FUNCTIONAL_GROUP_SMARTS = {
    "hydroxyl": "[OX2H]",
    "carbonyl": "[CX3]=[OX1]",
    "carboxyl": "[CX3](=O)[OX2H1]",
    "amine_primary": "[NX3;H2;!$(NC=O)]",
    "amine_secondary": "[NX3;H1;!$(NC=O)]",
    "amine_tertiary": "[NX3;H0;!$(NC=O)]",
    "amide": "[NX3][CX3](=[OX1])",
    "ester": "[CX3](=O)[OX2H0]",
    "ether": "[OD2]([#6])[#6]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "sulfonyl": "[SX4](=O)(=O)",
    "phosphate": "[PX4](=O)([OX2])",
    "halide": "[F,Cl,Br,I]",
    "nitrile": "[CX2]#[NX1]",
    "thiol": "[SX2H]",
    "aromatic_ring": "c1ccccc1",
}


def functional_group_boundary_mask(smiles: str, smarts_dict: dict | None = None) -> list[bool]:
    """
    官能团边界标注。
    在每个匹配到的官能团的第一个原子位置标记 True。
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return [False] * len(smiles)

    if smarts_dict is None:
        smarts_dict = FUNCTIONAL_GROUP_SMARTS

    # 收集所有官能团匹配的起始原子
    fg_start_atoms = set()
    for smarts in smarts_dict.values():
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:
            continue
        matches = mol.GetSubstructMatches(pattern)
        for match in matches:
            if match:
                fg_start_atoms.add(match[0])

    if not fg_start_atoms:
        return [False] * len(smiles)

    # 映射原子索引到 SMILES 字符位置
    mask = [False] * len(smiles)
    spans = parse_syntax_roles(smiles)
    atom_spans = []
    for span in spans:
        if span.role in (SyntaxRole.ATOM_ORGANIC, SyntaxRole.ATOM_AROMATIC,
                         SyntaxRole.BRACKET_OPEN):
            atom_spans.append(span)

    mol_reparse = Chem.MolFromSmiles(smiles)
    if mol_reparse is None:
        return mask

    output_order = list(
        mol_reparse.GetPropsAsDict().get("_smilesAtomOutputOrder", range(mol_reparse.GetNumAtoms()))
    )

    for i, atom_idx in enumerate(output_order):
        if atom_idx in fg_start_atoms and i < len(atom_spans):
            pos = atom_spans[i].start
            if pos < len(mask):
                mask[pos] = True

    return mask


def combined_chemistry_boundary_mask(smiles: str) -> list[bool]:
    """
    合并 BRICS + 官能团边界。
    任一标注为 True 则为 True。
    """
    brics = brics_boundary_mask(smiles)
    fg = functional_group_boundary_mask(smiles)
    return [b or f for b, f in zip(brics, fg)]
