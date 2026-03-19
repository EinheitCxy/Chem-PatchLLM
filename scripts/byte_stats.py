"""
Byte-level 统计分析脚本

- byte 频率分布图
- byte bigram 热力图
- 按 SMILES 语法角色分组的经验条件熵分布
- 输出图表到 outputs/
"""

import sys
from collections import Counter, defaultdict
from math import log
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# 添加项目根目录到 path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.boundary_annotator import SyntaxRole, syntax_role_per_byte

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "zinc250k_canonical.txt"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

# ── 论文风格设置 ──────────────────────────────────────────

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_smiles() -> list[str]:
    with open(DATA_FILE) as f:
        return [line.strip() for line in f if line.strip()]


def byte_frequency(smiles_list: list[str]) -> Counter:
    """统计所有 byte 的频率"""
    counter = Counter()
    for smi in smiles_list:
        counter.update(smi.encode("utf-8"))
    return counter


def byte_bigram_matrix(smiles_list: list[str]) -> np.ndarray:
    """构建 byte bigram 计数矩阵（只统计 SMILES 中实际出现的 byte）"""
    matrix = np.zeros((256, 256), dtype=np.int64)
    for smi in smiles_list:
        bs = smi.encode("utf-8")
        for i in range(len(bs) - 1):
            matrix[bs[i], bs[i + 1]] += 1
    return matrix


def empirical_conditional_entropy_by_role(
    smiles_list: list[str],
) -> dict[str, float]:
    """
    按语法角色分组，计算经验条件熵 H(x_t | role(x_t))。
    即：给定当前位置的语法角色，下一个 byte 的不确定性。
    """
    # role -> next_byte -> count
    role_next: dict[str, Counter] = defaultdict(Counter)

    for smi in smiles_list:
        roles = syntax_role_per_byte(smi)
        bs = smi.encode("utf-8")
        for i in range(len(bs) - 1):
            role_name = roles[i].value
            role_next[role_name][bs[i + 1]] += 1

    # 计算每个 role 的条件熵
    result = {}
    for role_name, counter in role_next.items():
        total = sum(counter.values())
        h = 0.0
        for count in counter.values():
            p = count / total
            if p > 0:
                h -= p * log(p)
        result[role_name] = h

    return result


def plot_byte_frequency(freq: Counter, output_dir: Path):
    """绘制 byte 频率分布图"""
    # 只显示出现过的 byte
    items = sorted(freq.items(), key=lambda x: -x[1])
    # 取 top 50
    top = items[:50]
    labels = []
    for b, _ in top:
        ch = chr(b) if 32 <= b < 127 else f"0x{b:02x}"
        labels.append(ch)
    counts = [c for _, c in top]

    fig, ax = plt.subplots(figsize=(14, 4))
    ax.bar(range(len(counts)), counts, color="#4C72B0", width=0.7)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Frequency")
    ax.set_title("Top 50 Byte Frequency Distribution (ZINC250K)")
    ax.set_yscale("log")
    fig.savefig(output_dir / "byte_frequency.png")
    plt.close(fig)
    print(f"  → {output_dir / 'byte_frequency.png'}")


def plot_bigram_heatmap(matrix: np.ndarray, output_dir: Path):
    """绘制 byte bigram 热力图（只显示 SMILES 常见 byte 范围）"""
    # 找出实际出现的 byte
    row_sums = matrix.sum(axis=1)
    col_sums = matrix.sum(axis=0)
    active = np.where((row_sums > 0) | (col_sums > 0))[0]

    if len(active) == 0:
        print("  ⚠ 无 bigram 数据")
        return

    sub = matrix[np.ix_(active, active)].astype(float)
    # log scale
    sub = np.log1p(sub)

    labels = [chr(b) if 32 <= b < 127 else f"{b:02x}" for b in active]

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        sub,
        xticklabels=labels,
        yticklabels=labels,
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"label": "log(1 + count)"},
    )
    ax.set_title("Byte Bigram Heatmap (ZINC250K)")
    ax.set_xlabel("Next byte")
    ax.set_ylabel("Current byte")
    ax.tick_params(labelsize=6)
    fig.savefig(output_dir / "byte_bigram_heatmap.png")
    plt.close(fig)
    print(f"  → {output_dir / 'byte_bigram_heatmap.png'}")


def plot_conditional_entropy_by_role(role_entropy: dict[str, float], output_dir: Path):
    """绘制按语法角色分组的条件熵分布"""
    # 按熵值排序
    items = sorted(role_entropy.items(), key=lambda x: -x[1])
    roles = [r for r, _ in items]
    entropies = [h for _, h in items]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = sns.color_palette("coolwarm", len(roles))
    bars = ax.barh(range(len(roles)), entropies, color=colors)
    ax.set_yticks(range(len(roles)))
    ax.set_yticklabels(roles, fontsize=9)
    ax.set_xlabel("Conditional Entropy H(next_byte | syntax_role)")
    ax.set_title("Empirical Conditional Entropy by SMILES Syntax Role")
    ax.invert_yaxis()

    # 标注数值
    for bar, h in zip(bars, entropies):
        ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{h:.3f}", va="center", fontsize=8)

    fig.savefig(output_dir / "conditional_entropy_by_role.png")
    plt.close(fig)
    print(f"  → {output_dir / 'conditional_entropy_by_role.png'}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("加载数据...")
    smiles_list = load_smiles()
    print(f"  SMILES 数量: {len(smiles_list)}")

    print("\n1. Byte 频率分布...")
    freq = byte_frequency(smiles_list)
    plot_byte_frequency(freq, OUTPUT_DIR)
    print(f"  唯一 byte 数: {len(freq)}")

    print("\n2. Byte bigram 热力图...")
    matrix = byte_bigram_matrix(smiles_list)
    plot_bigram_heatmap(matrix, OUTPUT_DIR)

    print("\n3. 按语法角色的条件熵...")
    role_entropy = empirical_conditional_entropy_by_role(smiles_list)
    plot_conditional_entropy_by_role(role_entropy, OUTPUT_DIR)
    print("  各角色条件熵:")
    for role, h in sorted(role_entropy.items(), key=lambda x: -x[1]):
        print(f"    {role:20s}: {h:.4f}")

    print("\n完成！所有图表已保存到 outputs/")


if __name__ == "__main__":
    main()
