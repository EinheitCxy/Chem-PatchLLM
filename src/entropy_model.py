"""
Entropy model helpers for autoregressive SMILES byte modeling.

This module keeps the tokenization contract consistent across:
- entropy-model training
- entropy-profile extraction
- dynamic patch-length generation
"""

from __future__ import annotations

from typing import Any

from src.smiles_dataloader import BOS_ID, EOS_ID, PAD_ID, VOCAB_SIZE, smiles_to_bytes

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover - exercised only in torch-less envs
    torch = None
    nn = None
    F = None


def smiles_lm_token_sequence(smiles: str) -> list[int]:
    """
    Return the full autoregressive token sequence:
    [BOS] + bytes(smiles) + [EOS]
    """
    return smiles_to_bytes(smiles)


def smiles_lm_inputs_and_targets(
    smiles: str,
    max_seq_len: int | None = None,
) -> tuple[list[int], list[int]]:
    """
    Build autoregressive inputs and next-token targets.

    If `max_seq_len` is provided, it bounds the input length (and therefore
    uses at most `max_seq_len + 1` total tokens including the shifted target).
    """
    tokens = smiles_lm_token_sequence(smiles)
    if max_seq_len is not None:
        tokens = tokens[: max_seq_len + 1]

    if len(tokens) < 2:
        return [], []

    return tokens[:-1], tokens[1:]


def smiles_entropy_from_output_entropies(
    output_entropies: list[float],
    smiles_len: int,
) -> list[float]:
    """
    Map autoregressive output entropies back to SMILES character positions.

    Output position 0 predicts the first SMILES byte given BOS, so the first
    `smiles_len` outputs align exactly with the SMILES bytes.
    """
    return output_entropies[:smiles_len]


def collate_entropy_batch(
    smiles_list: list[str],
    max_seq_len: int = 256,
) -> tuple[Any, Any, Any] | None:
    """
    Build a padded causal-LM batch.

    Returns:
        x: [B, L] input tokens
        y: [B, L] next-token targets
        mask: [B, L] float mask over non-padding positions
    """
    if torch is None:
        raise ModuleNotFoundError("torch is required for collate_entropy_batch")

    batch_x: list[list[int]] = []
    batch_y: list[list[int]] = []
    batch_mask: list[list[float]] = []

    for smi in smiles_list:
        x, y = smiles_lm_inputs_and_targets(smi, max_seq_len=max_seq_len)
        if not x:
            continue

        batch_x.append(x)
        batch_y.append(y)
        batch_mask.append([1.0] * len(x))

    if not batch_x:
        return None

    max_len = max(len(x) for x in batch_x)
    for i in range(len(batch_x)):
        pad_len = max_len - len(batch_x[i])
        batch_x[i] += [PAD_ID] * pad_len
        batch_y[i] += [PAD_ID] * pad_len
        batch_mask[i] += [0.0] * pad_len

    return (
        torch.tensor(batch_x, dtype=torch.int64),
        torch.tensor(batch_y, dtype=torch.int64),
        torch.tensor(batch_mask, dtype=torch.float32),
    )


if nn is not None:
    class ByteEntropyLM(nn.Module):
        """Small autoregressive byte-level LM for entropy extraction."""

        def __init__(
            self,
            vocab_size: int = VOCAB_SIZE,
            dim: int = 128,
            n_layers: int = 2,
            n_heads: int = 4,
            max_seq_len: int = 256,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.max_seq_len = max_seq_len
            self.token_embed = nn.Embedding(vocab_size, dim)
            self.pos_embed = nn.Embedding(max_seq_len, dim)
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=n_heads,
                dim_feedforward=dim * 4,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                encoder_layer,
                num_layers=n_layers,
            )
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, vocab_size)

        def _causal_mask(self, seq_len: int, device) -> Any:
            return torch.triu(
                torch.ones(seq_len, seq_len, dtype=torch.bool, device=device),
                diagonal=1,
            )

        def forward(self, x, padding_mask=None):
            """
            Args:
                x: [B, L] token ids
                padding_mask: [B, L] bool mask, True on padding positions
            """
            if x.size(1) > self.max_seq_len:
                raise ValueError(
                    f"seq_len {x.size(1)} exceeds max_seq_len {self.max_seq_len}"
                )

            positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
            h = self.token_embed(x) + self.pos_embed(positions)
            h = self.transformer(
                h,
                mask=self._causal_mask(x.size(1), x.device),
                src_key_padding_mask=padding_mask,
            )
            h = self.norm(h)
            return self.head(h)
else:
    class ByteEntropyLM:  # pragma: no cover - used only when torch is unavailable
        def __init__(self, *args, **kwargs):
            raise ModuleNotFoundError("torch is required for ByteEntropyLM")


def compute_smiles_entropy_profile(model, smiles: str, device="cpu") -> list[float]:
    """
    Compute per-character autoregressive entropy for a SMILES string.

    The returned list has length exactly `len(smiles)`.
    """
    if torch is None:
        raise ModuleNotFoundError("torch is required for compute_smiles_entropy_profile")

    if len(smiles) == 0:
        return []

    x_tokens, _ = smiles_lm_inputs_and_targets(smiles)
    if not x_tokens:
        return []

    x = torch.tensor([x_tokens], dtype=torch.int64, device=device)
    padding_mask = x.eq(PAD_ID)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        logits = model(x, padding_mask=padding_mask)[0]
        probs = F.softmax(logits, dim=-1)
        entropies = (
            -(probs * torch.log(probs + 1e-9)).sum(dim=-1)
        ).cpu().tolist()

    if was_training:
        model.train()

    return smiles_entropy_from_output_entropies(entropies, len(smiles))


__all__ = [
    "BOS_ID",
    "EOS_ID",
    "PAD_ID",
    "VOCAB_SIZE",
    "ByteEntropyLM",
    "collate_entropy_batch",
    "compute_smiles_entropy_profile",
    "smiles_entropy_from_output_entropies",
    "smiles_lm_inputs_and_targets",
    "smiles_lm_token_sequence",
]
