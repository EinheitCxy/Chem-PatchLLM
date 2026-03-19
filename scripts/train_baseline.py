"""
BLT Baseline 训练脚本

两种模式:
  --mode byte    : byte-level no-patch baseline (patch_size=1)
  --mode static  : BLT + static patch baseline

用法:
  python scripts/train_baseline.py --mode byte --epochs 5 --batch_size 32
  python scripts/train_baseline.py --mode static --patch_size 4 --epochs 5
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

# 添加项目根目录和 BLT 到 path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT.parent / "blt"))

from src.smiles_dataloader import (
    SmilesDataLoader,
    load_smiles,
    train_val_split,
    VOCAB_SIZE,
)

OUTPUT_DIR = PROJECT_ROOT / "outputs"
CKPT_DIR = OUTPUT_DIR / "checkpoints"
DATA_FILE = PROJECT_ROOT / "data" / "zinc250k_canonical.txt"


def compute_loss(p, y, mask, scale=1.0):
    """BLT 风格的 loss 计算"""
    tok_loss = scale * F.cross_entropy(
        p.flatten(0, 1), y.flatten(0, 1), reduction="none"
    )
    if mask is None:
        loss = tok_loss.mean()
    else:
        mask = mask.flatten(0, 1)
        tok_loss = tok_loss * mask
        loss = tok_loss.sum() / (mask.sum() + 1e-6)
    return loss, tok_loss


def create_model_args(args):
    """根据命令行参数创建 BLT 模型配置"""
    from bytelatent.model.blt import ByteLatentTransformerArgs

    is_byte_mode = args.mode == "byte"

    return ByteLatentTransformerArgs(
        # 基础参数
        vocab_size=VOCAB_SIZE,
        dim=args.dim,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dim_token=args.dim // 2,
        max_length=args.max_seq_len,
        max_seqlen=args.max_seq_len * args.batch_size,
        # Patching
        patching_mode="byte" if is_byte_mode else "static",
        patch_size=1 if is_byte_mode else args.patch_size,
        patch_in_forward=False,
        # Local encoder/decoder
        dim_local_encoder=args.dim // 2,
        dim_local_decoder=args.dim // 2,
        n_layers_local_encoder=2,
        n_layers_local_decoder=2,
        use_local_encoder_transformer=not is_byte_mode,
        # Cross attention（byte mode 不需要）
        cross_attn_encoder=not is_byte_mode,
        cross_attn_decoder=not is_byte_mode,
        cross_attn_k=8 if not is_byte_mode else 0,
        cross_attn_nheads=max(1, args.n_heads // 2),
        cross_attn_all_layers_encoder=True,
        cross_attn_all_layers_decoder=True,
        cross_attn_window_encoder=args.max_seq_len,
        cross_attn_window_decoder=args.max_seq_len,
        cross_attn_use_flex_attention=False,
        cross_attn_init_by_pooling=True,
        # Attention
        attn_impl="sdpa",
        attn_bias_type="block_causal",
        local_attention_window_len=args.max_seq_len,
        # 其他
        max_encoder_seq_length=args.max_seq_len,
        pad_to_max_length=False,
        non_linearity="swiglu",
        use_rope=True,
        downsampling_by_pooling="max",
        encoder_lm_loss=False,
        tie_local_encoder_decoder_logits=False,
        log_patch_lengths=False,
        # Hash embeddings 关闭
        encoder_hash_byte_group_size=[4],
        encoder_hash_byte_group_vocab=50002,
        encoder_hash_byte_group_nb_functions=3,
        # Init
        init_use_gaussian=True,
        init_use_depth="current",
        alpha_depth="disabled",
        # Recompute 关闭
        recompute_fc1_out=False,
        recompute_fc3_out=False,
        recompute_attn=False,
        custom_bwd=False,
        layer_ckpt="none",
        eos_id=2,
    )


def batch_to_device(batch_dict, device):
    """将 numpy batch 转为 torch tensor 并移到 device"""
    x = torch.from_numpy(batch_dict["x"]).long().to(device)
    y = torch.from_numpy(batch_dict["y"]).long().to(device)
    mask = torch.from_numpy(batch_dict["mask"]).float().to(device)
    patch_lengths = torch.from_numpy(batch_dict["patch_lengths"]).long().to(device)
    return x, y, mask, patch_lengths


def train_one_epoch(model, dataloader, optimizer, scheduler, device, epoch):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    total_tokens = 0
    n_batches = 0

    for batch_dict in dataloader:
        x, y, mask, patch_lengths = batch_to_device(batch_dict, device)

        output = model(tokens=x, patch_lengths=patch_lengths)
        loss, _ = compute_loss(output, y, mask)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        total_loss += loss.item() * mask.sum().item()
        total_tokens += mask.sum().item()
        n_batches += 1

        if n_batches % 50 == 0:
            avg_loss = total_loss / (total_tokens + 1e-6)
            bpc = avg_loss / math.log(2)
            print(f"  [epoch {epoch}] batch {n_batches}/{len(dataloader)} | loss={avg_loss:.4f} | bpc={bpc:.4f}")

    avg_loss = total_loss / (total_tokens + 1e-6)
    return avg_loss


@torch.no_grad()
def evaluate(model, dataloader, device):
    """在 val set 上评估"""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch_dict in dataloader:
        x, y, mask, patch_lengths = batch_to_device(batch_dict, device)
        output = model(tokens=x, patch_lengths=patch_lengths)
        loss, _ = compute_loss(output, y, mask)
        total_loss += loss.item() * mask.sum().item()
        total_tokens += mask.sum().item()

    avg_loss = total_loss / (total_tokens + 1e-6)
    bpc = avg_loss / math.log(2)
    ppl = math.exp(min(avg_loss, 20))  # cap to avoid overflow
    return {"loss": avg_loss, "bpc": bpc, "perplexity": ppl}


def main():
    parser = argparse.ArgumentParser(description="Train BLT baseline on SMILES")
    parser.add_argument("--mode", choices=["byte", "static"], default="static")
    parser.add_argument("--patch_size", type=int, default=4)
    parser.add_argument("--dim", type=int, default=256)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=0, help="0 = use all data")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 加载数据
    print("加载数据...")
    smiles_list = load_smiles(DATA_FILE)
    if args.max_samples > 0:
        smiles_list = smiles_list[: args.max_samples]
    train_smiles, val_smiles = train_val_split(smiles_list)
    print(f"  Train: {len(train_smiles)}, Val: {len(val_smiles)}")

    # 数据加载器
    train_loader = SmilesDataLoader(
        train_smiles,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        patch_size=args.patch_size if args.mode == "static" else 1,
        mode=args.mode,
        shuffle=True,
        seed=args.seed,
    )
    val_loader = SmilesDataLoader(
        val_smiles,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        patch_size=args.patch_size if args.mode == "static" else 1,
        mode=args.mode,
        shuffle=False,
    )

    # 构建模型
    print(f"构建模型 (mode={args.mode}, dim={args.dim}, layers={args.n_layers})...")
    model_args = create_model_args(args)
    from bytelatent.model.blt import ByteLatentTransformer
    model = ByteLatentTransformer(model_args).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量: {n_params:,} ({n_params / 1e6:.1f}M)")

    # Optimizer + Scheduler
    total_steps = len(train_loader) * args.epochs
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=args.lr * 0.1
    )

    # 训练
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    run_name = f"{args.mode}_ps{args.patch_size}_d{args.dim}_l{args.n_layers}"
    history = {"train_loss": [], "val_loss": [], "val_bpc": [], "val_ppl": []}
    best_val_loss = float("inf")

    print(f"\n开始训练: {run_name}")
    print(f"  Total steps: {total_steps}, Batches/epoch: {len(train_loader)}")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device, epoch)
        val_metrics = evaluate(model, val_loader, device)
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_metrics["loss"])
        history["val_bpc"].append(val_metrics["bpc"])
        history["val_ppl"].append(val_metrics["perplexity"])

        print(
            f"Epoch {epoch}/{args.epochs} ({elapsed:.0f}s) | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_bpc={val_metrics['bpc']:.4f} | "
            f"val_ppl={val_metrics['perplexity']:.2f}"
        )

        # 保存最优 checkpoint
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            ckpt_path = CKPT_DIR / f"{run_name}_best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_metrics["loss"],
                    "args": vars(args),
                    "model_args_dict": model_args.model_dump(),
                },
                ckpt_path,
            )
            print(f"  → 保存 checkpoint: {ckpt_path}")

    # 保存训练历史
    history_path = OUTPUT_DIR / f"{run_name}_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"\n训练历史: {history_path}")

    # 画训练曲线
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        epochs_range = range(1, args.epochs + 1)

        ax1.plot(epochs_range, history["train_loss"], "o-", label="Train")
        ax1.plot(epochs_range, history["val_loss"], "o-", label="Val")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title(f"{run_name} Loss")
        ax1.legend()

        ax2.plot(epochs_range, history["val_bpc"], "o-", color="green")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Bits per Character")
        ax2.set_title(f"{run_name} BPC")

        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"{run_name}_curves.png", dpi=150)
        plt.close(fig)
        print(f"训练曲线: {OUTPUT_DIR / f'{run_name}_curves.png'}")
    except Exception as e:
        print(f"跳过画图: {e}")

    print("\n完成！")


if __name__ == "__main__":
    main()
