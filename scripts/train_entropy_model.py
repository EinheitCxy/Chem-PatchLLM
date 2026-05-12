"""
训练 entropy model（小型 causal byte-level LM）

用于 Step 2：提取严格自回归的神经 entropy 作为动态 patching 的依据。
"""

import argparse
import math
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.entropy_model import ByteEntropyLM, collate_entropy_batch
from src.smiles_dataloader import PAD_ID, VOCAB_SIZE, load_smiles, train_val_split

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "zinc250k_canonical.txt"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "entropy_models"


def train_epoch(model, dataloader, optimizer, device, max_seq_len):
    model.train()
    total_loss, total_tokens = 0.0, 0

    for smiles_batch in tqdm(dataloader, desc="Training"):
        batch = collate_entropy_batch(smiles_batch, max_seq_len=max_seq_len)
        if batch is None:
            continue

        x, y, mask = [t.to(device) for t in batch]
        logits = model(x, padding_mask=x.eq(PAD_ID))
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
        loss = (loss * mask.flatten()).sum() / (mask.sum() + 1e-6)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item() * mask.sum().item()
        total_tokens += mask.sum().item()

    return total_loss / (total_tokens + 1e-6)


def evaluate(model, dataloader, device, max_seq_len):
    model.eval()
    total_loss, total_tokens = 0.0, 0

    with torch.no_grad():
        for smiles_batch in dataloader:
            batch = collate_entropy_batch(smiles_batch, max_seq_len=max_seq_len)
            if batch is None:
                continue

            x, y, mask = [t.to(device) for t in batch]
            logits = model(x, padding_mask=x.eq(PAD_ID))
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none")
            loss_sum = (loss * mask.flatten()).sum().item()

            total_loss += loss_sum
            total_tokens += mask.sum().item()

    avg_loss = total_loss / (total_tokens + 1e-6)
    return avg_loss, avg_loss / math.log(2), math.exp(min(avg_loss, 20))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--max_seq_len", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("加载数据...")
    smiles_list = load_smiles(DATA_FILE)
    if args.max_samples:
        smiles_list = smiles_list[:args.max_samples]
    train_smiles, val_smiles = train_val_split(smiles_list)
    print(f"  Train: {len(train_smiles)}, Val: {len(val_smiles)}")

    # 简单 dataloader
    def make_loader(smiles, batch_size):
        for i in range(0, len(smiles), batch_size):
            yield smiles[i:i+batch_size]

    model = ByteEntropyLM(
        vocab_size=VOCAB_SIZE,
        dim=args.dim,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        max_seq_len=args.max_seq_len,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(
        f"\n模型: dim={args.dim}, layers={args.n_layers}, heads={args.n_heads}, "
        f"max_seq_len={args.max_seq_len}, device={device}"
    )
    print(f"参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M\n")

    best_val_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(
            model,
            make_loader(train_smiles, args.batch_size),
            optimizer,
            device,
            args.max_seq_len,
        )
        val_loss, val_bpc, val_ppl = evaluate(
            model,
            make_loader(val_smiles, args.batch_size),
            device,
            args.max_seq_len,
        )

        print(f"Epoch {epoch}/{args.epochs}")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, BPC: {val_bpc:.4f}, PPL: {val_ppl:.2f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = OUTPUT_DIR / f"entropy_model_d{args.dim}_l{args.n_layers}_best.pt"
            torch.save({
                "model_state_dict": model.state_dict(),
                "dim": args.dim,
                "n_layers": args.n_layers,
                "n_heads": args.n_heads,
                "max_seq_len": args.max_seq_len,
                "dropout": args.dropout,
                "vocab_size": VOCAB_SIZE,
                "val_loss": val_loss,
            }, ckpt_path)
            print(f"  → Saved: {ckpt_path}")

    print("\n训练完成！")


if __name__ == "__main__":
    main()
