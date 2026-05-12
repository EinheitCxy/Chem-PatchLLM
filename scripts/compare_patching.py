"""
对比不同 patching 策略

比较 static vs entropy-driven vs chemistry-rule 的：
- patch 长度分布
- 边界与化学结构对齐度
"""

import argparse
import sys
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.smiles_dataloader import load_smiles
from src.boundary_annotator import combined_chemistry_boundary_mask
from src.patching_strategies import ape_boundary_mask, boundary_metrics
from src.ngram_entropy import ByteNgramModel

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "zinc250k_canonical.txt"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def boundary_to_patch_lengths(mask: list[bool]) -> list[int]:
    """将 boundary mask 转为 patch_lengths"""
    if not mask:
        return []
    boundaries = [i for i, b in enumerate(mask) if b]
    if not boundaries or boundaries[0] != 0:
        boundaries = [0] + boundaries

    lengths = []
    for i in range(len(boundaries) - 1):
        lengths.append(boundaries[i + 1] - boundaries[i])
    lengths.append(len(mask) - boundaries[-1])
    return lengths


def analyze_strategy(smiles_list, strategy_name, strategy_fn, gold_fn):
    """分析单个策略"""
    all_lengths = []
    all_metrics = []

    for smi in smiles_list:
        pred_mask = strategy_fn(smi)
        gold_mask = gold_fn(smi)

        if len(pred_mask) != len(gold_mask) or len(pred_mask) == 0:
            continue

        lengths = boundary_to_patch_lengths(pred_mask)
        all_lengths.extend(lengths)

        m = boundary_metrics(pred_mask, gold_mask)
        all_metrics.append(m)

    avg_metrics = {
        "precision": np.mean([m["precision"] for m in all_metrics]),
        "recall": np.mean([m["recall"] for m in all_metrics]),
        "f1": np.mean([m["f1"] for m in all_metrics]),
        "iou": np.mean([m["iou"] for m in all_metrics]),
    }

    return {
        "name": strategy_name,
        "patch_lengths": all_lengths,
        "avg_length": np.mean(all_lengths),
        "metrics": avg_metrics,
    }


def plot_comparison(results, output_path):
    """绘制对比图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # 左图：patch 长度分布
    for r in results:
        counts = Counter(r["patch_lengths"])
        lengths = sorted(counts.keys())
        freqs = [counts[l] / sum(counts.values()) for l in lengths]
        ax1.plot(lengths, freqs, marker="o", label=f"{r['name']} (avg={r['avg_length']:.1f})", alpha=0.7)

    ax1.set_xlabel("Patch Length")
    ax1.set_ylabel("Frequency")
    ax1.set_title("Patch Length Distribution")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 右图：边界对齐度
    names = [r["name"] for r in results]
    f1_scores = [r["metrics"]["f1"] for r in results]
    iou_scores = [r["metrics"]["iou"] for r in results]

    x = np.arange(len(names))
    width = 0.35
    ax2.bar(x - width/2, f1_scores, width, label="F1", alpha=0.8)
    ax2.bar(x + width/2, iou_scores, width, label="IoU", alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=15)
    ax2.set_ylabel("Score")
    ax2.set_title("Boundary Alignment with Chemistry")
    ax2.legend()
    ax2.grid(alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"  → {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_samples", type=int, default=5000)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("加载数据...")
    smiles_list = load_smiles(DATA_FILE)[:args.n_samples]
    print(f"  样本数: {len(smiles_list)}")

    print("\n训练 N-gram entropy model...")
    ngram_model = ByteNgramModel(n=5)
    ngram_model.train(smiles_list)

    strategies = {
        "APE": ape_boundary_mask,
        "Entropy (N-gram)": lambda s: ngram_model.entropy_boundary_mask(s, threshold=1.0),
        "Chemistry": combined_chemistry_boundary_mask,
    }

    print("\n分析各策略...")
    results = []
    for name, fn in strategies.items():
        print(f"  {name}...")
        r = analyze_strategy(smiles_list, name, fn, combined_chemistry_boundary_mask)
        results.append(r)
        print(f"    Avg patch length: {r['avg_length']:.2f}")
        print(f"    F1: {r['metrics']['f1']:.4f}, IoU: {r['metrics']['iou']:.4f}")

    print("\n生成对比图...")
    plot_comparison(results, OUTPUT_DIR / "patching_comparison.png")

    print("\n完成！")


if __name__ == "__main__":
    main()
