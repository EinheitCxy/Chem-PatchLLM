"""
Train ChemPatchLLM from a single experiment YAML.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import ChemPatchLLM
from src.experiment_config import experiment_config_to_dict, load_experiment_config
from src.smiles_dataloader import load_smiles, text_to_bytes, train_val_split


def collate(smiles_list: list[str], max_seq_len: int, device: torch.device):
    # Pack: concatenate all texts into one stream, slice into fixed-length chunks
    stream = []
    for s in smiles_list:
        stream.extend(text_to_bytes(s))
    # need at least one full chunk of (max_seq_len + 1) for x/y shift
    if len(stream) < max_seq_len + 1:
        return None
    # trim to multiple of max_seq_len
    n_chunks = (len(stream) - 1) // max_seq_len
    stream = stream[: n_chunks * max_seq_len + 1]
    t = torch.tensor(stream, dtype=torch.long, device=device)
    x = t[:-1].view(n_chunks, max_seq_len)
    y = t[1:].view(n_chunks, max_seq_len)
    mask = torch.ones(n_chunks, max_seq_len, dtype=torch.float32, device=device)
    return x, y, mask, torch.zeros(n_chunks, max_seq_len, dtype=torch.bool, device=device)


def make_batches(smiles_list: list[str], batch_size: int, shuffle: bool, seed: int):
    import numpy as np

    indices = list(range(len(smiles_list)))
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)
    for start in range(0, len(indices), batch_size):
        yield [smiles_list[index] for index in indices[start : start + batch_size]]


def load_balancing_loss(
    boundary_prob: torch.Tensor,
    boundary_bool: torch.Tensor,
    target_compression: float,
) -> torch.Tensor:
    true_ratio = boundary_bool.float().mean()
    avg_prob = boundary_prob.mean()
    scale = target_compression / (target_compression - 1)
    return (
        ((1 - true_ratio) * (1 - avg_prob))
        + (true_ratio * avg_prob * (target_compression - 1))
    ) * scale


def compute_lm_loss(logits, targets, mask):
    loss = F.cross_entropy(
        logits.flatten(0, 1),
        targets.flatten(0, 1),
        reduction="none",
    )
    flat_mask = mask.flatten(0, 1)
    return (loss * flat_mask).sum() / (flat_mask.sum() + 1e-6)


def train_one_epoch(model, smiles, config, optimizer, scheduler, device, shuffle_seed, boundary_threshold):
    model.train()
    total_loss = 0.0
    total_tokens = 0.0

    for batch_smiles in make_batches(
        smiles,
        config.train.batch_size,
        shuffle=True,
        seed=shuffle_seed,    ):
        batch = collate(batch_smiles, config.model.max_seq_len, device)
        if batch is None:
            continue
        x, y, mask, pad_mask = batch

        logits, boundary_prob = model(
            x,
            padding_mask=pad_mask,
            return_boundary_prob=True,
        )
        lm_loss = compute_lm_loss(logits, y, mask)
        boundary_bool = boundary_prob >= boundary_threshold
        lb_loss = load_balancing_loss(
            boundary_prob,
            boundary_bool,
            target_compression=config.train.target_compression,
        )
        loss = lm_loss + config.train.lb_coeff * lb_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
        optimizer.step()
        scheduler.step()

        token_count = mask.sum().item()
        total_loss += lm_loss.item() * token_count
        total_tokens += token_count
        yield lm_loss.item(), token_count


@torch.no_grad()
def evaluate(model, smiles, config, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0.0

    for batch_smiles in make_batches(
        smiles,
        config.train.batch_size,
        shuffle=False,
        seed=config.train.seed,
    ):
        batch = collate(batch_smiles, config.model.max_seq_len, device)
        if batch is None:
            continue
        x, y, mask, pad_mask = batch
        logits = model(x, padding_mask=pad_mask)
        loss = compute_lm_loss(logits, y, mask)
        token_count = mask.sum().item()
        total_loss += loss.item() * token_count
        total_tokens += token_count

    avg_loss = total_loss / (total_tokens + 1e-6)
    return {
        "loss": avg_loss,
        "bpc": avg_loss / math.log(2),
        "ppl": math.exp(min(avg_loss, 20)),
    }


def _resolve_project_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--resume", type=Path, default=None, help="Absolute path to checkpoint to resume from")
    args = parser.parse_args()

    # DDP setup
    ddp = "RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
    else:
        rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    config = load_experiment_config(args.config)
    torch.manual_seed(config.train.seed + rank)
    if is_main:
        print(f"Device: {device}, world_size: {dist.get_world_size() if ddp else 1}")

    # W&B init (rank-0 only, enabled by default)
    wb = config.wandb
    if is_main and wb.enabled:
        import wandb
        wandb.init(
            project=wb.project,
            entity=wb.entity or None,
            name=config.output.run_name,
            tags=wb.tags or None,
            config=experiment_config_to_dict(config),
        )

    smiles_path = _resolve_project_path(config.data.path)
    smiles_list = load_smiles(smiles_path)
    train_smiles, val_smiles = train_val_split(
        smiles_list,
        val_ratio=config.data.val_ratio,
        seed=config.train.seed,
    )
    if config.data.max_samples > 0:
        # truncate after split to preserve val set representativeness
        train_smiles = train_smiles[: config.data.max_samples]
    if is_main:
        print(f"Train: {len(train_smiles)}, Val: {len(val_smiles)}")

    model = ChemPatchLLM(config.model).to(device)
    if ddp:
        model = DDP(model, device_ids=[local_rank])
    raw_model = model.module if ddp else model
    param_count = sum(p.numel() for p in raw_model.parameters())
    if is_main:
        print(f"Params: {param_count:,} ({param_count / 1e6:.2f}M)")

    flops_per_byte_raw = config.output.train_flops_per_byte * 1e6
    bytes_per_step = config.train.batch_size * config.model.max_seq_len
    steps_per_epoch = max(len(train_smiles) // max(config.train.batch_size, 1), 1)

    stop_flops = config.train.stop_flops
    if stop_flops > 0:
        total_steps = max(int(stop_flops / (flops_per_byte_raw * bytes_per_step)), 1)
        max_epochs = max(total_steps // steps_per_epoch + 1, 1)
    else:
        total_steps = steps_per_epoch * config.train.epochs
        max_epochs = config.train.epochs

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.train.lr,
        betas=config.train.betas,
        weight_decay=config.train.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
        eta_min=config.train.lr * 0.1,
    )

    checkpoint_dir = _resolve_project_path(config.output.checkpoint_dir)
    history_file = _resolve_project_path(config.output.history_file)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_file.parent.mkdir(parents=True, exist_ok=True)

    history = {"step": [], "train_loss": [], "val_bpc": [], "val_ppl": []}
    best_val_loss = float("inf")
    total_flos = 0.0
    global_step = 0
    window_loss, window_tokens = 0.0, 0.0
    eval_interval = config.train.eval_interval
    world_size = dist.get_world_size() if ddp else 1
    theoretical_peak = float(os.environ.get("GPU_PEAK_FLOPS", 312e12))

    # Resume from checkpoint
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        raw_model.load_state_dict(ckpt["model_state_dict"])
        global_step = ckpt.get("step", 0)
        best_val_loss = ckpt.get("val_loss", float("inf"))
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if is_main:
            print(f"Resumed from {args.resume} at step {global_step}")

    for epoch in range(1, max_epochs + 1):
        for step_loss, step_tokens in train_one_epoch(
            model, train_smiles, config, optimizer, scheduler, device,
            shuffle_seed=config.train.seed + global_step,
            boundary_threshold=raw_model.boundary_threshold,
        ):
            global_step += 1
            window_loss += step_loss * step_tokens
            window_tokens += step_tokens
            total_flos += config.output.train_flops_per_byte * 1e6 * step_tokens

            if global_step % eval_interval != 0:
                continue

            train_loss = window_loss / max(window_tokens, 1)
            window_loss, window_tokens = 0.0, 0.0

            t0 = time.time()
            # DDP: only rank-0 runs eval, then broadcast val loss
            if is_main:
                val = evaluate(raw_model, val_smiles, config, device)
                val_loss_tensor = torch.tensor(val["loss"], device=device)
            else:
                val_loss_tensor = torch.tensor(0.0, device=device)
            if ddp:
                dist.broadcast(val_loss_tensor, src=0)
            if not is_main:
                loss_v = val_loss_tensor.item()
                val = {"loss": loss_v, "bpc": loss_v / math.log(2), "ppl": math.exp(min(loss_v, 20))}
            elapsed = time.time() - t0

            history["step"].append(global_step)
            history["train_loss"].append(train_loss)
            history["val_bpc"].append(val["bpc"])
            history["val_ppl"].append(val["ppl"])

            if is_main:
                print(
                    f"step {global_step} | train_loss={train_loss:.4f} | "
                    f"val_bpc={val['bpc']:.4f} | val_ppl={val['ppl']:.2f}"
                )

            if is_main and wb.enabled:
                import wandb
                tokens_per_sec = config.train.batch_size * config.model.max_seq_len * world_size / max(elapsed, 1e-6)
                mfu = config.output.train_flops_per_byte * 1e6 * tokens_per_sec / theoretical_peak
                wandb.log({
                    "train/loss": train_loss,
                    "val/loss": val["loss"],
                    "val/bpc": val["bpc"],
                    "val/ppl": val["ppl"],
                    "lr": scheduler.get_last_lr()[0],
                    "throughput/tokens_per_sec": tokens_per_sec,
                    "throughput/mfu": mfu,
                    "flops/total_gflops": total_flos / 1e9,
                }, step=global_step)

            if is_main and val["loss"] < best_val_loss:
                best_val_loss = val["loss"]
                checkpoint_path = checkpoint_dir / f"{config.output.run_name}_best.pt"
                torch.save(
                    {
                        "step": global_step,
                        "model_state_dict": raw_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "val_loss": val["loss"],
                        "val_bpc": val["bpc"],
                        "config": experiment_config_to_dict(config),
                    },
                    checkpoint_path,
                )
                print(f"  -> checkpoint: {checkpoint_path}")
                if wb.enabled:
                    import wandb
                    wandb.save(str(checkpoint_path))

            if stop_flops > 0 and total_flos >= stop_flops:
                if is_main:
                    print(f"Reached stop_flops={stop_flops:.2e} at step {global_step}, stopping.")
                break
        else:
            continue
        break

    if is_main:
        history_file.write_text(json.dumps(history, indent=2))
        if wb.enabled:
            import wandb
            wandb.finish()
        print("Done.")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
