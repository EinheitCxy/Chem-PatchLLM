"""
核心可视化脚本

- 单分子多策略边界对比图
- 批量统计对比表
- Entropy profile 叠加化学边界
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.boundary_annotator import (
    combined_chemistry_boundary_mask,
    syntax_role_per_byte,
    SyntaxRole,
)
from src.patching_strategies import (
    fixed_boundary_mask,
    syntax_aware_boundary_mask,
    chemistry_rule_boundary_mask,
    bpe_delim_boundary_mask,
    evaluate_strategy,
)
from src.ngram_entropy import ByteNgramModel

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "zinc250k_canonical.txt"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# 策略颜色映射
STRATEGY_COLORS = {
    "Fixed-4": "#E24A33",
    "Fixed-8": "#348ABD",
    "Syntax": "#988ED5",
    "Chemistry": "#FBC15E",
    "BPE-delim": "#8EBA42",
    "Entropy": "#FFB5B8",
}


def load_smiles() -> list[str]:
    with open(DATA_FILE) as f:
        return [line.strip() for line in f if line.strip()]


def plot_single_molecule_comparison(
    smiles: str,
    entropy_model: ByteNgramModel | None = None,
    output_path: Path | None = None,
):
    """
    单分子多策略边界对比图。
    每行一个策略，用竖线标记边界位置，底部显示 SMILES 字符。
    """
    strategies = {
        "Fixed-4": lambda s: fixed_boundary_mask(s, 4),
        "Fixed-8": lambda s: fixed_boundary_mask(s, 8),
        "Syntax": syntax_aware_boundary_mask,
        "Chemistry": chemistry_rule_boundary_mask,
        "BPE-delim": bpe_delim_boundary_mask,
    }

    if entropy_model is not None:
        strategies["Entropy"] = lambda s: entropy_model.entropy_boundary_mask(s, threshold=1.0)

    n_strategies = len(strategies)
    n_chars = len(smiles)

    fig, axes = plt.subplots(
        n_strategies, 1,
        figsize=(max(12, n_chars * 0.25), n_strategies * 0.8 + 1),
        sharex=True,
    )
    if n_strategies == 1:
        axes = [axes]

    for ax, (name, fn) in zip(axes, strategies.items()):
        mask = fn(smiles)
        color = STRATEGY_COLORS.get(name, "#333333")

        for i, is_boundary in enumerate(mask):
            if is_boundary:
                ax.axvline(x=i, color=color, linewidth=1.5, alpha=0.8)

        ax.set_xlim(-0.5, n_chars - 0.5)
        ax.set_ylim(0, 1)
        ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)

    # 底部显示 SMILES 字符
    axes[-1].set_xticks(range(n_chars))
    axes[-1].set_xticklabels(list(smiles), fontsize=7, fontfamily="monospace")
    axes[-1].spines["bottom"].set_visible(True)

    fig.suptitle(f"Boundary Comparison: {smiles[:60]}{'...' if len(smiles) > 60 else ''}", fontsize=11)
    fig.tight_layout()

    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
        print(f"  → {output_path}")
    else:
        plt.show()


def plot_entropy_with_boundaries(
    smiles: str,
    entropy_model: ByteNgramModel,
    output_path: Path | None = None,
):
    """
    Entropy profile 叠加化学边界的可视化。
    上方：entropy 曲线 + 阈值线
    下方：化学边界 + entropy 边界对比
    """
    entropies = entropy_model.entropy_profile(smiles)
    chem_mask = combined_chemistry_boundary_mask(smiles)
    ent_mask = entropy_model.entropy_boundary_mask(smiles, threshold=1.0)
    roles = syntax_role_per_byte(smiles)

    n = len(smiles)
    x = np.arange(n)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(12, n * 0.25), 5), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1]})

    # 上方：entropy profile
    # 按语法角色着色
    role_colors = {
        SyntaxRole.ATOM_ORGANIC: "#4C72B0",
        SyntaxRole.ATOM_AROMATIC: "#55A868",
        SyntaxRole.BRACKET_OPEN: "#C44E52",
        SyntaxRole.BRACKET_CLOSE: "#C44E52",
        SyntaxRole.BRACKET_CONTENT: "#DD8452",
        SyntaxRole.BOND: "#8172B3",
        SyntaxRole.RING_CLOSURE: "#937860",
        SyntaxRole.BRANCH_OPEN: "#DA8BC3",
        SyntaxRole.BRANCH_CLOSE: "#DA8BC3",
        SyntaxRole.CHARGE: "#8C8C8C",
        SyntaxRole.CHIRALITY: "#CCB974",
    }

    for i in range(n):
        color = role_colors.get(roles[i], "#333333")
        ax1.bar(i, entropies[i], color=color, width=0.8, alpha=0.7)

    ax1.axhline(y=1.0, color="red", linestyle="--", linewidth=0.8, alpha=0.6, label="threshold=1.0")
    ax1.set_ylabel("Conditional Entropy")
    ax1.set_title(f"Entropy Profile: {smiles[:50]}{'...' if len(smiles) > 50 else ''}")
    ax1.legend(fontsize=8)

    # 下方：边界对比
    for i in range(n):
        if chem_mask[i]:
            ax2.axvline(x=i, color="#FBC15E", linewidth=2, alpha=0.8)
        if ent_mask[i]:
            ax2.plot(i, 0.5, "v", color="#E24A33", markersize=6)

    ax2.set_xlim(-0.5, n - 0.5)
    ax2.set_ylim(0, 1)
    ax2.set_yticks([])
    ax2.set_ylabel("Boundaries", rotation=0, ha="right", va="center")

    # 图例
    legend_elements = [
        mpatches.Patch(color="#FBC15E", alpha=0.8, label="Chemistry boundary"),
        plt.Line2D([0], [0], marker="v", color="#E24A33", linestyle="None", markersize=6, label="Entropy boundary"),
    ]
    ax2.legend(handles=legend_elements, fontsize=8, loc="upper right")

    ax2.set_xticks(range(n))
    ax2.set_xticklabels(list(smiles), fontsize=7, fontfamily="monospace")

    fig.tight_layout()
    if output_path:
        fig.savefig(output_path)
        plt.close(fig)
        print(f"  → {output_path}")
    else:
        plt.show()


def print_batch_metrics(smiles_list: list[str], entropy_model: ByteNgramModel | None = None):
    """打印批量统计对比表"""
    strategies = {
        "Fixed-4": lambda s: fixed_boundary_mask(s, 4),
        "Fixed-8": lambda s: fixed_boundary_mask(s, 8),
        "Syntax": syntax_aware_boundary_mask,
        "BPE-delim": bpe_delim_boundary_mask,
    }
    if entropy_model is not None:
        strategies["Entropy"] = lambda s: entropy_model.entropy_boundary_mask(s, threshold=1.0)

    print(f"\n{'Strategy':<15} {'Precision':>10} {'Recall':>10} {'F1':>10} {'IoU':>10}")
    print("-" * 58)

    results = {}
    for name, fn in strategies.items():
        m = evaluate_strategy(smiles_list, fn)
        results[name] = m
        print(f"{name:<15} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f} {m['iou']:>10.4f}")

    return results


def save_metrics_table(results: dict, output_path: Path):
    """保存指标表格为文本文件"""
    with open(output_path, "w") as f:
        f.write(f"{'Strategy':<15} {'Precision':>10} {'Recall':>10} {'F1':>10} {'IoU':>10}\n")
        f.write("-" * 58 + "\n")
        for name, m in results.items():
            f.write(f"{name:<15} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f} {m['iou']:>10.4f}\n")
    print(f"  → {output_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("加载数据...")
    smiles_list = load_smiles()
    print(f"  SMILES 数量: {len(smiles_list)}")

    # 选择代表性分子
    # 短、中、长各一个
    by_len = sorted(smiles_list, key=len)
    examples = [
        by_len[len(by_len) // 10],       # 短
        by_len[len(by_len) // 2],         # 中
        by_len[int(len(by_len) * 0.9)],   # 长
    ]

    # 训练 N-gram 模型
    print("\n训练 5-gram entropy 模型...")
    model = ByteNgramModel(n=5)
    model.train(smiles_list)
    stats = model.get_stats()
    print(f"  contexts: {stats['unique_contexts']}, ngrams: {stats['total_ngrams']}")

    # 单分子对比图
    print("\n生成单分子边界对比图...")
    for idx, smi in enumerate(examples):
        print(f"  [{idx}] {smi[:60]}...")
        plot_single_molecule_comparison(
            smi, entropy_model=model,
            output_path=OUTPUT_DIR / f"boundary_comparison_{idx}.png",
        )

    # Entropy profile 图
    print("\n生成 entropy profile 图...")
    for idx, smi in enumerate(examples):
        plot_entropy_with_boundaries(
            smi, model,
            output_path=OUTPUT_DIR / f"entropy_profile_{idx}.png",
        )

    # 批量统计
    print("\n批量统计（前 5000 条）...")
    sample = smiles_list[:5000]
    results = print_batch_metrics(sample, entropy_model=model)
    save_metrics_table(results, OUTPUT_DIR / "strategy_metrics.txt")

    print("\n完成！")


if __name__ == "__main__":
    main()
