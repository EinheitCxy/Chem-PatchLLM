"""
Generate SMILES from a trained ChemPatchLLM checkpoint.

Usage:
  uv run python scripts/generate.py --checkpoint outputs/.../best.pt \
      --config config/your_config.yaml --n 10 [--prompt "CC"] [--temperature 1.0]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import ChemPatchLLM
from src.experiment_config import load_experiment_config
from src.smiles_dataloader import BOS_ID, EOS_ID, PAD_ID, smiles_to_bytes


@torch.no_grad()
def generate(
    model: ChemPatchLLM,
    prompt_bytes: list[int],
    max_new_tokens: int,
    temperature: float,
    device: torch.device,
) -> list[int]:
    tokens = list(prompt_bytes)
    for _ in range(max_new_tokens):
        x = torch.tensor([tokens[-model.max_seq_len:]], dtype=torch.long, device=device)
        logits = model(x)  # (1, l, vocab)
        next_logits = logits[0, -1] / max(temperature, 1e-6)
        probs = torch.softmax(next_logits, dim=-1)
        next_tok = torch.multinomial(probs, 1).item()
        tokens.append(next_tok)
        if next_tok == EOS_ID:
            break
    return tokens


def decode_smiles(tokens: list[int]) -> str:
    """Strip BOS/EOS/PAD and decode bytes to SMILES string."""
    inner = [t for t in tokens if t not in (BOS_ID, EOS_ID, PAD_ID)]
    return bytes(inner).decode("utf-8", errors="replace")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--n", type=int, default=10, help="Number of molecules to generate")
    parser.add_argument("--prompt", type=str, default="", help="SMILES prefix (optional)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    config = load_experiment_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model = ChemPatchLLM(config.model).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint (epoch {ckpt.get('epoch', '?')}, val_bpc={ckpt.get('val_bpc', '?')})")

    prompt_bytes = [BOS_ID] + list(args.prompt.encode("utf-8")) if args.prompt else [BOS_ID]

    for i in range(args.n):
        tokens = generate(model, prompt_bytes, args.max_new_tokens, args.temperature, device)
        print(f"{i+1:3d}: {decode_smiles(tokens)}")


if __name__ == "__main__":
    main()
