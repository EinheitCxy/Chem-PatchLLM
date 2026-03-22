"""
BLT Baseline 评估脚本

- 加载 checkpoint，在 val set 上计算 loss/bpc/perplexity
- 提取每个位置的 entropy profile（用模型预测 logits）
- 与 Step 0 的 N-gram entropy profile 对比
- 评估 entropy-driven 边界与化学边界的对齐度

用法:
  python scripts/eval_baseline.py --checkpoint outputs/checkpoints/static_ps4_d256_l4_best.pt
  python scripts/eval_baseline.py --checkpoint outputs/checkpoints/byte_ps1_d256_l4_best.pt
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "blt"))

from src.smiles_dataloader import (
    SmilesDataLoader,
    load_smiles,
    smiles_to_bytes,
    train_val_split,
    OFFSET,
    PAD_ID,
    VOCAB_SIZE,
)
from src.boundary_annotator import combined_chemistry_boundary_mask
from src.patching_strategies import boundary_metrics

OUTPUT_DIR = PROJECT_ROOT / "outputs"
DATA_FILE = PROJECT_ROOT / "data" / "zinc250k_canonical.txt"


def load_checkpoint(ckpt_path, device):
    """加载 checkpoint 并重建模型"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    train_args = ckpt["args"]
    model_args_dict = ckpt["model_args_dict"]

    from bytelatent.model.blt import ByteLatentTransformerArgs, ByteLatentTransformer

    model_args = ByteLatentTransformerArgs(**model_args_dict)
    model = ByteLatentTransformer(model_args).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    return model, model_args, train_args


@torch.no_grad()
def compute_entropy_profile(model, smiles: str, device, patch_size=4, mode="static"):
    """
    用训练好的模型计算单个 SMILES 的 entropy profile。
    返回每个 byte 位置的条件熵（不含 BOS/EOS）。
    """
    tokens = smiles_to_bytes(smiles)
    seq_len = len(tokens)

    # 构造单样本 batch
    x = np.array([tokens], dtype=np.int64)

    if mode == "static":
        # 对齐到 patch_size
        padded_len = math.ceil(seq_len / patch_size) * patch_size
        x_padded = np.full((1, padded_len), PAD_ID, dtype=np.int64)
        x_padded[0, :seq_len] = x[0]
        x = x_padded
        y = np.full((1, padded_len), PAD_ID, dtype=np.int64)
        y[0, : seq_len - 1] = tokens[1:]
        n_patches = padded_len // patch_size
        patch_lengths = np.array([[patch_size] * n_patches], dtype=np.int64)
    else:
        # byte mode: y 也用手动右移，与 build_batch 一致
        y = np.full((1, seq_len), PAD_ID, dtype=np.int64)
        y[0, : seq_len - 1] = tokens[1:]
        patch_lengths = np.array([[1] * seq_len], dtype=np.int64)

    x_t = torch.from_numpy(x).long().to(device)
    patch_lengths_t = torch.from_numpy(patch_lengths).long().to(device)

    # Forward
    logits = model(tokens=x_t, patch_lengths=patch_lengths_t)

    # 计算每个位置的 entropy
    log_probs = F.log_softmax(logits[0], dim=-1)  # [seq_len, vocab]
    probs = torch.exp(log_probs)
    entropy = -(log_probs * probs).sum(dim=-1)  # [seq_len]
    entropy = entropy.cpu().numpy()

    # 只返回 SMILES 字符对应的位置（去掉 BOS，截断到原始长度-1）
    # BOS 在位置 0，SMILES 字符从位置 1 开始
    # entropy[i] 是预测位置 i+1 的不确定性
    smiles_entropy = entropy[1 : len(smiles) + 1]
    return smiles_entropy.tolist()


def entropy_to_boundary_mask(entropies: list[float], threshold: float = 1.0) -> list[bool]:
    """将 entropy profile 转为 boundary mask"""
    mask = [False] * len(entropies)
    if len(entropies) > 0:
        mask[0] = True
    for i in range(1, len(entropies)):
        if entropies[i] > threshold:
            mask[i] = True
    return mask


def main():
    parser = argparse.ArgumentParser(description="Evaluate BLT baseline")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n_entropy_samples", type=int, default=500,
                        help="用多少条 SMILES 做 entropy 分析")
    parser.add_argument("--entropy_threshold", type=float, default=1.0)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 加载模型
    print(f"加载 checkpoint: {args.checkpoint}")
    model, model_args, train_args = load_checkpoint(args.checkpoint, device)
    mode = train_args["mode"]
    patch_size = train_args.get("patch_size", 4)
    print(f"  Mode: {mode}, Patch size: {patch_size}")

    # 加载数据
    smiles_list = load_smiles(DATA_FILE)
    _, val_smiles = train_val_split(smiles_list)
    print(f"  Val set: {len(val_smiles)} SMILES")

    # 1. Val set 整体评估
    print("\n1. Val set 评估...")
    val_loader = SmilesDataLoader(
        val_smiles,
        batch_size=train_args.get("batch_size", 32),
        max_seq_len=train_args.get("max_seq_len", 256),
        patch_size=patch_size if mode == "static" else 1,
        mode=mode,
        shuffle=False,
    )

    total_loss = 0.0
    total_tokens = 0
    for batch_dict in val_loader:
        x = torch.from_numpy(batch_dict["x"]).long().to(device)
        y = torch.from_numpy(batch_dict["y"]).long().to(device)
        mask = torch.from_numpy(batch_dict["mask"]).float().to(device)
        pl = torch.from_numpy(batch_dict["patch_lengths"]).long().to(device)

        output = model(tokens=x, patch_lengths=pl)
        tok_loss = F.cross_entropy(output.flatten(0, 1), y.flatten(0, 1), reduction="none")
        tok_loss = tok_loss * mask.flatten(0, 1)
        total_loss += tok_loss.sum().item()
        total_tokens += mask.sum().item()

    val_loss = total_loss / (total_tokens + 1e-6)
    val_bpc = val_loss / math.log(2)
    val_ppl = math.exp(min(val_loss, 20))
    print(f"  Loss: {val_loss:.4f}, BPC: {val_bpc:.4f}, PPL: {val_ppl:.2f}")

    # 2. Entropy profile 分析
    print(f"\n2. Entropy profile 分析 ({args.n_entropy_samples} samples)...")
    sample_smiles = val_smiles[: args.n_entropy_samples]

    all_metrics = []
    all_entropies_by_role = {}

    for smi in sample_smiles:
        try:
            ent_profile = compute_entropy_profile(model, smi, device, patch_size, mode)
        except Exception:
            continue

        if len(ent_profile) != len(smi):
            continue

        # Entropy → boundary → 与化学边界对比
        ent_mask = entropy_to_boundary_mask(ent_profile, threshold=args.entropy_threshold)
        chem_mask = combined_chemistry_boundary_mask(smi)

        if len(ent_mask) == len(chem_mask) and len(ent_mask) > 0:
            m = boundary_metrics(ent_mask, chem_mask)
            all_metrics.append(m)

    if all_metrics:
        avg_p = np.mean([m["precision"] for m in all_metrics])
        avg_r = np.mean([m["recall"] for m in all_metrics])
        avg_f1 = np.mean([m["f1"] for m in all_metrics])
        avg_iou = np.mean([m["iou"] for m in all_metrics])
        print(f"  Neural entropy → chemistry boundary alignment:")
        print(f"    Precision: {avg_p:.4f}")
        print(f"    Recall:    {avg_r:.4f}")
        print(f"    F1:        {avg_f1:.4f}")
        print(f"    IoU:       {avg_iou:.4f}")
    else:
        avg_p = avg_r = avg_f1 = avg_iou = 0.0
        print("  ⚠ 无有效 entropy 分析结果")

    # 3. 保存结果
    results = {
        "checkpoint": args.checkpoint,
        "mode": mode,
        "patch_size": patch_size,
        "val_loss": val_loss,
        "val_bpc": val_bpc,
        "val_ppl": val_ppl,
        "entropy_boundary_alignment": {
            "threshold": args.entropy_threshold,
            "n_samples": len(all_metrics),
            "precision": avg_p,
            "recall": avg_r,
            "f1": avg_f1,
            "iou": avg_iou,
        },
    }

    run_name = Path(args.checkpoint).stem
    results_path = OUTPUT_DIR / f"{run_name}_eval.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n结果已保存: {results_path}")

    # 4. 可视化几个 entropy profile 示例
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        examples = sample_smiles[:3]
        for idx, smi in enumerate(examples):
            try:
                ent = compute_entropy_profile(model, smi, device, patch_size, mode)
            except Exception:
                continue
            if len(ent) != len(smi):
                continue

            chem = combined_chemistry_boundary_mask(smi)
            n = len(smi)

            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(12, n * 0.25), 4),
                                            sharex=True, gridspec_kw={"height_ratios": [3, 1]})

            ax1.bar(range(n), ent, color="#4C72B0", width=0.8, alpha=0.7)
            ax1.axhline(y=args.entropy_threshold, color="red", linestyle="--", linewidth=0.8, alpha=0.6)
            ax1.set_ylabel("Neural Entropy")
            ax1.set_title(f"Neural Entropy Profile ({mode}): {smi[:50]}...")

            for i in range(n):
                if chem[i]:
                    ax2.axvline(x=i, color="#FBC15E", linewidth=2, alpha=0.8)
                if ent[i] > args.entropy_threshold:
                    ax2.plot(i, 0.5, "v", color="#E24A33", markersize=5)

            ax2.set_xlim(-0.5, n - 0.5)
            ax2.set_ylim(0, 1)
            ax2.set_yticks([])
            ax2.set_xticks(range(n))
            ax2.set_xticklabels(list(smi), fontsize=6, fontfamily="monospace")

            fig.tight_layout()
            fig.savefig(OUTPUT_DIR / f"{run_name}_entropy_{idx}.png", dpi=150)
            plt.close(fig)
            print(f"  → {OUTPUT_DIR / f'{run_name}_entropy_{idx}.png'}")

    except Exception as e:
        print(f"跳过可视化: {e}")

    print("\n评估完成！")


if __name__ == "__main__":
    main()
