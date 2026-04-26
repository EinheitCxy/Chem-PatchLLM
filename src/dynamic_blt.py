"""
Chem-PatchLLM: routing + local chunk encoder + pluggable patch backbone.
"""

from __future__ import annotations

import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.experiment_config import BLTBackboneConfig, HNetBackboneConfig, ModelConfig

try:
    from einops import rearrange, repeat
except ModuleNotFoundError:  # pragma: no cover - optional fast path
    rearrange = None
    repeat = None

try:
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
except ModuleNotFoundError:  # pragma: no cover - optional fast path
    mamba_chunk_scan_combined = None


class RoutingModule(nn.Module):
    """
    Boundary probability via cosine dissimilarity.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            self.q.weight.copy_(torch.eye(d_model))
            self.k.weight.copy_(torch.eye(d_model))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        cos = F.cosine_similarity(
            self.q(h[:, :-1]),
            self.k(h[:, 1:]),
            dim=-1,
        )
        p = torch.clamp((1.0 - cos) / 2.0, 0.0, 1.0)
        ones = torch.ones(h.size(0), 1, device=h.device, dtype=p.dtype)
        return torch.cat([ones, p], dim=1)


class LocalEncoder(nn.Module):
    """
    Encodes a variable-length byte chunk into one patch vector.
    """

    def __init__(self, d_model: int, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.patch_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.cross_attn = nn.MultiheadAttention(
            d_model,
            n_heads,
            batch_first=True,
            dropout=0.0,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward_chunk(self, chunk: torch.Tensor) -> torch.Tensor:
        enc = self.encoder(chunk)
        out, _ = self.cross_attn(self.patch_query, enc, enc)
        return self.norm(out.squeeze(1))

    def forward(
        self,
        h: torch.Tensor,
        boundary_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, hidden_dim = h.shape
        all_patches: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]

        for batch_idx in range(batch_size):
            starts = boundary_mask[batch_idx].nonzero(as_tuple=True)[0].tolist()
            if not starts:
                starts = [0]
            ends = starts[1:] + [seq_len]
            for start, end in zip(starts, ends):
                chunk = h[batch_idx, start:end].unsqueeze(0)
                patch_vec = self.forward_chunk(chunk)
                all_patches[batch_idx].append(patch_vec.squeeze(0))

        max_patches = max(len(patches) for patches in all_patches)
        patch_vecs = h.new_zeros(batch_size, max_patches, hidden_dim)
        patch_mask = torch.zeros(
            batch_size,
            max_patches,
            dtype=torch.bool,
            device=h.device,
        )
        for batch_idx, patches in enumerate(all_patches):
            if not patches:
                continue
            patch_vecs[batch_idx, : len(patches)] = torch.stack(patches)
            patch_mask[batch_idx, : len(patches)] = True

        return patch_vecs, patch_mask


class BLTBackbone(nn.Module):
    def __init__(self, shell_dim: int, config: BLTBackboneConfig):
        super().__init__()
        if shell_dim != config.d_model:
            raise ValueError(
                "BLT backbone expects model.d_model == model.backbone.d_model"
            )
        layer = nn.TransformerEncoderLayer(
            d_model=shell_dim,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward or shell_dim * 4,
            dropout=config.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.n_layers)

    def forward(self, patch_vecs: torch.Tensor, patch_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(patch_vecs, src_key_padding_mask=~patch_mask)


def _extract_innermost_layout(arch_layout):
    current = arch_layout
    while isinstance(current, list):
        if len(current) == 1:
            current = current[0]
        elif len(current) == 3:
            current = current[1]
        else:
            raise ValueError(f"Invalid HNet arch_layout: {arch_layout!r}")
    if not isinstance(current, str):
        raise ValueError(f"Invalid HNet innermost layout: {current!r}")
    return current


def _parse_transformer_depth(layout: str) -> int:
    pieces = re.findall(r"([mMtT])(\d+)", layout)
    if not pieces:
        raise ValueError(f"Unable to parse HNet layout string: {layout}")

    depth = 0
    for block_type, count_str in pieces:
        if block_type not in ("t", "T"):
            raise ValueError(
                "ChemPatchLLM HNet backbone only supports transformer innermost layouts"
            )
        depth += int(count_str)
    return depth


class HNetBackboneAdapter(nn.Module):
    """
    HNet-style patch backbone using the innermost arch_layout stage.
    """

    def __init__(self, shell_dim: int, config: HNetBackboneConfig):
        super().__init__()
        inner_dim = config.d_model[-1]
        self.input_proj = (
            nn.Identity() if shell_dim == inner_dim else nn.Linear(shell_dim, inner_dim)
        )
        self.output_proj = (
            nn.Identity() if shell_dim == inner_dim else nn.Linear(inner_dim, shell_dim)
        )
        inner_layout = _extract_innermost_layout(config.arch_layout)
        depth = _parse_transformer_depth(inner_layout)
        n_heads = config.attn_cfg.num_heads[-1]
        feedforward_dim = config.d_intermediate[-1] or inner_dim * 4
        layer = nn.TransformerEncoderLayer(
            d_model=inner_dim,
            nhead=n_heads,
            dim_feedforward=feedforward_dim,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)

    def forward(self, patch_vecs: torch.Tensor, patch_mask: torch.Tensor) -> torch.Tensor:
        hidden_states = self.input_proj(patch_vecs)
        hidden_states = self.encoder(
            hidden_states,
            src_key_padding_mask=~patch_mask,
        )
        return self.output_proj(hidden_states)


class DeChunkLayer(nn.Module):
    """
    H-Net-style EMA deaggregation with optional mamba fast path.
    """

    def __init__(self, d_model: int, headdim: int = 32, block_size: int = 256):
        super().__init__()
        if d_model % headdim != 0:
            raise ValueError("d_model must be divisible by headdim")
        self.d_model = d_model
        self.headdim = headdim
        self.block_size = block_size
        self.nheads = d_model // headdim

    def _fallback_scan(
        self,
        patch_states: torch.Tensor,
        boundary_prob: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_dim = patch_states.shape
        output = torch.zeros(
            batch_size,
            seq_len,
            hidden_dim,
            dtype=patch_states.dtype,
            device=patch_states.device,
        )
        running = torch.zeros(
            batch_size,
            hidden_dim,
            dtype=patch_states.dtype,
            device=patch_states.device,
        )
        for position in range(seq_len):
            prob = boundary_prob[:, position].unsqueeze(-1).to(patch_states.dtype)
            running = prob * patch_states[:, position] + (1.0 - prob) * running
            output[:, position] = running
        return output

    def forward(
        self,
        patch_vecs: torch.Tensor,
        boundary_prob: torch.Tensor,
        boundary_mask: torch.Tensor,
    ) -> torch.Tensor:
        patch_idx = (
            torch.cumsum(boundary_mask.long(), dim=1) - 1
        ).clamp(0, patch_vecs.size(1) - 1)
        patch_states = patch_vecs.gather(
            1,
            patch_idx.unsqueeze(-1).expand(-1, -1, self.d_model),
        )

        if (
            mamba_chunk_scan_combined is None
            or rearrange is None
            or repeat is None
            or not patch_states.is_cuda
        ):
            return self._fallback_scan(patch_states, boundary_prob)

        prob = boundary_prob.clamp(1e-4, 1 - 1e-4).float()
        dt = torch.log(1.0 / (1.0 - prob))
        x = (patch_states / dt.unsqueeze(-1)).to(torch.bfloat16)
        a = -torch.ones(self.nheads, device=patch_states.device, dtype=torch.float32)
        b = prob.to(torch.bfloat16)
        out = mamba_chunk_scan_combined(
            rearrange(x, "b l (h p) -> b l h p", p=self.headdim),
            repeat(dt.to(torch.bfloat16), "b l -> b l h", h=self.nheads),
            a,
            rearrange(b, "b l -> b l 1 1"),
            rearrange(torch.ones_like(b), "b l -> b l 1 1"),
            chunk_size=self.block_size,
        )
        return rearrange(out, "b l h p -> b l (h p)").to(patch_states.dtype)


class ChemPatchLLM(nn.Module):
    """
    Fixed routing/chunking shell with a pluggable patch-level backbone.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.boundary_threshold = config.boundary_threshold
        self.max_seq_len = config.max_seq_len

        self.byte_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embed = nn.Embedding(config.max_seq_len, config.d_model)
        self.routing = RoutingModule(config.d_model)
        self.local_encoder = LocalEncoder(
            d_model=config.d_model,
            n_heads=config.local_encoder.n_heads,
            n_layers=config.local_encoder.n_layers,
        )
        self.backbone = self._build_backbone(config)
        self.dechunk = DeChunkLayer(
            d_model=config.d_model,
            headdim=config.dechunk.headdim,
            block_size=config.dechunk.block_size,
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size)

    def _build_backbone(self, config: ModelConfig) -> nn.Module:
        backbone_config = config.backbone
        if isinstance(backbone_config, BLTBackboneConfig):
            return BLTBackbone(config.d_model, backbone_config)
        if isinstance(backbone_config, HNetBackboneConfig):
            return HNetBackboneAdapter(config.d_model, backbone_config)
        raise TypeError(f"Unsupported backbone config: {type(backbone_config)!r}")

    def _boundary_mask(
        self,
        boundary_prob: torch.Tensor,
        training: bool,
    ) -> torch.Tensor:
        hard = (boundary_prob >= self.boundary_threshold).float()
        if training:
            return hard - boundary_prob.detach() + boundary_prob
        return hard

    def _to_bool_mask(self, boundary_soft: torch.Tensor) -> torch.Tensor:
        return boundary_soft >= self.boundary_threshold

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        return_boundary_prob: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        _, seq_len = x.shape
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        hidden_states = self.byte_embed(x) + self.pos_embed(positions)

        boundary_prob = self.routing(hidden_states)
        boundary_soft = self._boundary_mask(boundary_prob, self.training)
        boundary_bool = self._to_bool_mask(boundary_soft)

        if padding_mask is not None:
            boundary_bool = boundary_bool & (~padding_mask)
            boundary_bool[:, 0] = ~padding_mask[:, 0]
        else:
            boundary_bool[:, 0] = True

        patch_vecs, patch_mask = self.local_encoder(hidden_states, boundary_bool)
        patch_out = self.backbone(patch_vecs, patch_mask)
        byte_hidden = self.norm(
            self.dechunk(patch_out, boundary_prob, boundary_bool)
        )
        logits = self.head(byte_hidden)

        if return_boundary_prob:
            return logits, boundary_prob
        return logits

    @torch.no_grad()
    def boundary_probs(self, x: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        hidden_states = self.byte_embed(x) + self.pos_embed(positions)
        return self.routing(hidden_states)
