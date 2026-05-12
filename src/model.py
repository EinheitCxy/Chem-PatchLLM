"""
Chem-PatchLLM: routing + local chunk encoder + pluggable patch backbone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from flash_attn import flash_attn_qkvpacked_func
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from mamba_ssm.modules.mamba2 import Mamba2

from src.experiment_config import BLTBackboneConfig, HNetBackboneConfig, ModelConfig


# ── Routing ───────────────────────────────────────────────────────────────────

class RoutingModule(nn.Module):
    """Boundary probability via cosine dissimilarity."""

    def __init__(self, d_model: int):
        super().__init__()
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        with torch.no_grad():
            self.q.weight.copy_(torch.eye(d_model))
            self.k.weight.copy_(torch.eye(d_model))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (b l d)
        cos = F.cosine_similarity(self.q(h[:, :-1]), self.k(h[:, 1:]), dim=-1)
        p = torch.clamp((1.0 - cos) / 2.0, 0.0, 1.0)
        ones = torch.ones(h.size(0), 1, device=h.device, dtype=p.dtype)
        return torch.cat([ones, p], dim=1)  # (b l)


# ── Local Encoder ─────────────────────────────────────────────────────────────

class LocalEncoder(nn.Module):
    """Encodes a variable-length byte chunk into one patch vector."""

    def __init__(self, d_model: int, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.patch_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True, dropout=0.0)
        self.norm = nn.LayerNorm(d_model)

    def _encode_chunk(self, chunk: torch.Tensor) -> torch.Tensor:
        # chunk: (1 l d) → (1 d)
        enc = self.encoder(chunk)
        out, _ = self.cross_attn(self.patch_query, enc, enc)
        return self.norm(rearrange(out, "1 1 d -> 1 d"))

    def forward(
        self, h: torch.Tensor, boundary_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, l, d = h.shape
        all_patches: list[list[torch.Tensor]] = [[] for _ in range(b)]

        for bi in range(b):
            starts = boundary_mask[bi].nonzero(as_tuple=True)[0].tolist() or [0]
            ends = starts[1:] + [l]
            for s, e in zip(starts, ends):
                if s < e:
                    all_patches[bi].append(self._encode_chunk(h[bi, s:e].unsqueeze(0)).squeeze(0))

        max_p = max(len(p) for p in all_patches)
        patch_vecs = h.new_zeros(b, max_p, d)
        patch_mask = torch.zeros(b, max_p, dtype=torch.bool, device=h.device)
        for bi, patches in enumerate(all_patches):
            if patches:
                patch_vecs[bi, :len(patches)] = torch.stack(patches)
                patch_mask[bi, :len(patches)] = True
        return patch_vecs, patch_mask


# ── BLT Backbone ──────────────────────────────────────────────────────────────

class BLTBackbone(nn.Module):
    def __init__(self, shell_dim: int, config: BLTBackboneConfig):
        super().__init__()
        self.input_proj = nn.Linear(shell_dim, config.d_model) if shell_dim != config.d_model else nn.Identity()
        self.output_proj = nn.Linear(config.d_model, shell_dim) if shell_dim != config.d_model else nn.Identity()
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model, nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward or config.d_model * 4,
            dropout=config.dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=config.n_layers)

    def forward(self, patch_vecs: torch.Tensor, patch_mask: torch.Tensor) -> torch.Tensor:
        return self.output_proj(self.encoder(self.input_proj(patch_vecs), src_key_padding_mask=~patch_mask))


# ── HNet helpers ──────────────────────────────────────────────────────────────

def _stage_value(value, stage_idx: int):
    return value[stage_idx] if isinstance(value, list) else value


def _parse_hnet_layout(layout: str) -> list[str]:
    pieces = re.findall(r"([mMtT])(\d+)", layout)
    if not pieces:
        raise ValueError(f"Unable to parse HNet layout string: {layout}")
    return [t for block_type, n in pieces for t in [block_type] * int(n)]


def _default_headdim(d_model: int) -> int:
    for c in (32, 16, 8, 4, 2, 1):
        if d_model % c == 0:
            return c
    return 1


class _StraightThroughOnes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.ones_like(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


def _straight_through_ones(x: torch.Tensor) -> torch.Tensor:
    return _StraightThroughOnes.apply(x)


# ── HNet blocks ───────────────────────────────────────────────────────────────

class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_intermediate: int):
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_intermediate * 2)
        self.out_proj = nn.Linear(d_intermediate, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, value = self.in_proj(x).chunk(2, dim=-1)
        return self.out_proj(F.silu(gate) * value)


class HNetAttentionMixer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, window_size: int, rotary_emb_dim: int):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.window_size = window_size
        eff = max(0, min(rotary_emb_dim, self.head_dim))
        self.rotary_emb_dim = eff - (eff % 2)
        self.qkv_proj = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)

    def _apply_rotary(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rotary_emb_dim == 0:
            return q, k
        # q, k: (b h l d)
        seq_len, device = q.size(-2), q.device
        inv_freq = 1.0 / (10000 ** (torch.arange(0, self.rotary_emb_dim, 2, device=device, dtype=torch.float32) / self.rotary_emb_dim))
        freqs = torch.outer(torch.arange(seq_len, device=device, dtype=torch.float32), inv_freq)
        cos = freqs.cos().repeat_interleave(2, dim=-1).to(q.dtype)
        sin = freqs.sin().repeat_interleave(2, dim=-1).to(q.dtype)
        # cos/sin: (l r) → broadcast over (b h l r)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            r = x[..., :self.rotary_emb_dim]
            x_odd, x_even = r[..., 1::2], r[..., ::2]
            rotated = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
            r = r * cos + rotated * sin
            return torch.cat((r, x[..., self.rotary_emb_dim:]), dim=-1)

        return rotate(q), rotate(k)

    def forward(self, hidden_states: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, l, _ = hidden_states.shape
        h, d = self.num_heads, self.head_dim

        # (b l 3hd) → (b l 3 h d)
        qkv = rearrange(self.qkv_proj(hidden_states), "b l (three h d) -> b l three h d", three=3, h=h, d=d)

        if self.rotary_emb_dim > 0:
            q = rearrange(qkv[:, :, 0], "b l h d -> b h l d")
            k = rearrange(qkv[:, :, 1], "b l h d -> b h l d")
            q, k = self._apply_rotary(q, k)
            qkv[:, :, 0] = rearrange(q, "b h l d -> b l h d")
            qkv[:, :, 1] = rearrange(k, "b h l d -> b l h d")

        window = (self.window_size, -1) if self.window_size >= 0 else (-1, -1)
        out = flash_attn_qkvpacked_func(qkv.to(torch.bfloat16), causal=True, window_size=window)
        # out: (b l h d) → (b l hd)
        out = rearrange(out.to(hidden_states.dtype), "b l h d -> b l (h d)")
        out = self.out_proj(out)
        if mask is not None:
            out = out * rearrange(mask.to(out.dtype), "b l -> b l 1")
        return out


class HNetSSMMixer(nn.Module):
    def __init__(self, d_model: int, d_state: int, d_conv: int, expand: int):
        super().__init__()
        self.d_conv = d_conv
        self.mixer = Mamba2(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, hidden_states: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.mixer(hidden_states)


class HNetBlock(nn.Module):
    def __init__(self, arch_type: str, d_model: int, d_intermediate: int,
                 num_heads: int, window_size: int, rotary_emb_dim: int, ssm_cfg: dict):
        super().__init__()
        self.uses_mlp = arch_type in ("T", "M")
        self.norm1 = nn.LayerNorm(d_model)
        if arch_type in ("t", "T"):
            self.mixer = HNetAttentionMixer(d_model, num_heads, window_size, rotary_emb_dim)
        elif arch_type in ("m", "M"):
            self.mixer = HNetSSMMixer(d_model=d_model, **ssm_cfg)
        else:
            raise ValueError(f"Unsupported HNet block type: {arch_type}")
        if self.uses_mlp:
            self.norm2 = nn.LayerNorm(d_model)
            self.mlp = SwiGLU(d_model, d_intermediate or d_model * 4)
        else:
            self.norm2 = self.mlp = None

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x), mask)
        if self.mlp is not None:
            x = x + self.mlp(self.norm2(x))
        if mask is not None:
            x = x * rearrange(mask.to(x.dtype), "b l -> b l 1")
        return x


class HNetIsotropic(nn.Module):
    def __init__(self, config: HNetBackboneConfig, stage_idx: int, layout: str):
        super().__init__()
        d = config.d_model[stage_idx]
        ssm_cfg = {k: _stage_value(getattr(config.ssm_cfg, k), stage_idx)
                   for k in ("d_state", "d_conv", "expand")}
        self.blocks = nn.ModuleList([
            HNetBlock(
                arch_type=t, d_model=d,
                d_intermediate=config.d_intermediate[stage_idx],
                num_heads=_stage_value(config.attn_cfg.num_heads, stage_idx),
                window_size=_stage_value(config.attn_cfg.window_size, stage_idx),
                rotary_emb_dim=_stage_value(config.attn_cfg.rotary_emb_dim, stage_idx),
                ssm_cfg=ssm_cfg,
            )
            for t in _parse_hnet_layout(layout)
        ])
        self.final_norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, mask)
        x = self.final_norm(x)
        if mask is not None:
            x = x * rearrange(mask.to(x.dtype), "b l -> b l 1")
        return x


# ── DeChunk ───────────────────────────────────────────────────────────────────

class DeChunkLayer(nn.Module):
    """H-Net-style EMA deaggregation; uses mamba fast path on CUDA."""

    def __init__(self, d_model: int, headdim: int = 32, block_size: int = 256):
        super().__init__()
        if d_model % headdim != 0:
            raise ValueError("d_model must be divisible by headdim")
        self.d_model = d_model
        self.headdim = headdim
        self.block_size = block_size
        self.nheads = d_model // headdim

    def _cpu_scan(self, states: torch.Tensor, prob: torch.Tensor) -> torch.Tensor:
        # states: (b l d), prob: (b l)
        b, l, d = states.shape
        out = torch.zeros_like(states)
        running = states.new_zeros(b, d)
        for i in range(l):
            p = rearrange(prob[:, i], "b -> b 1")
            running = p * states[:, i] + (1.0 - p) * running
            out[:, i] = running
        return out

    def forward(self, patch_vecs: torch.Tensor, boundary_prob: torch.Tensor,
                boundary_mask: torch.Tensor) -> torch.Tensor:
        patch_idx = (torch.cumsum(boundary_mask.long(), dim=1) - 1).clamp(0, patch_vecs.size(1) - 1)
        states = patch_vecs.gather(1, repeat(patch_idx, "b l -> b l d", d=self.d_model))

        if not states.is_cuda:
            return self._cpu_scan(states, boundary_prob)

        prob = boundary_prob.clamp(1e-4, 1 - 1e-4).float()
        dt = torch.log(1.0 / (1.0 - prob))
        x = rearrange((states / rearrange(dt, "b l -> b l 1")).to(torch.bfloat16), "b l (h p) -> b l h p", p=self.headdim)
        a = -torch.ones(self.nheads, device=states.device, dtype=torch.float32)
        b_ssm = rearrange(prob.to(torch.bfloat16), "b l -> b l 1 1")
        out = mamba_chunk_scan_combined(
            x,
            repeat(dt.to(torch.bfloat16), "b l -> b l h", h=self.nheads),
            a, b_ssm,
            rearrange(torch.ones_like(boundary_prob.to(torch.bfloat16)), "b l -> b l 1 1"),
            chunk_size=self.block_size,
        )
        return rearrange(out, "b l h p -> b l (h p)").to(states.dtype)


# ── HNet Stage / Backbone ─────────────────────────────────────────────────────

@dataclass
class HNetRoutingOutput:
    boundary_prob: torch.Tensor
    boundary_mask: torch.Tensor
    selected_probs: torch.Tensor


class HNetRoutingModule(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.routing = RoutingModule(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> HNetRoutingOutput:
        prob = self.routing(x)
        bmask = (prob > 0.5) & mask
        bmask[:, 0] = mask[:, 0]
        sel = torch.where(bmask, prob, 1.0 - prob)
        return HNetRoutingOutput(prob, bmask, rearrange(sel, "b l -> b l 1"))


class HNetChunkLayer(nn.Module):
    def forward(self, x: torch.Tensor, boundary_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = boundary_mask.sum(dim=-1)
        next_len = int(num_tokens.max().item())
        l, device = x.shape[1], x.device
        token_idx = torch.arange(l, device=device)[None, :] + (~boundary_mask).long() * l
        sorted_idx = torch.argsort(token_idx, dim=1)
        compact = x.gather(1, repeat(sorted_idx[:, :next_len], "b l -> b l d", d=x.shape[-1]))
        compact_mask = torch.arange(next_len, device=device)[None, :] < num_tokens[:, None]
        return compact, compact_mask


class HNetStage(nn.Module):
    def __init__(self, config: HNetBackboneConfig, stage_idx: int, layout):
        super().__init__()
        self.stage_dim = config.d_model[stage_idx]
        self.is_innermost = len(layout) == 1

        if stage_idx == 0:
            self.input_proj = self.output_proj = self.pad_dimension = None
        else:
            prev_dim = config.d_model[stage_idx - 1]
            if self.stage_dim > prev_dim:
                self.pad_dimension = nn.Parameter(torch.zeros(self.stage_dim - prev_dim))
                self.input_proj = self.output_proj = None
            elif self.stage_dim < prev_dim:
                self.input_proj = nn.Linear(prev_dim, self.stage_dim)
                self.output_proj = nn.Linear(self.stage_dim, prev_dim)
                self.pad_dimension = None
            else:
                self.input_proj = self.output_proj = self.pad_dimension = None

        if self.is_innermost:
            self.main_network = HNetIsotropic(config, stage_idx, layout[0])
        else:
            self.encoder = HNetIsotropic(config, stage_idx, layout[0])
            self.routing_module = HNetRoutingModule(self.stage_dim)
            self.chunk_layer = HNetChunkLayer()
            self.main_network = HNetStage(config, stage_idx + 1, layout[1])
            self.dechunk_layer = DeChunkLayer(
                d_model=self.stage_dim,
                headdim=_default_headdim(self.stage_dim),
                block_size=_stage_value(config.ssm_cfg.chunk_size, stage_idx),
            )
            self.decoder = HNetIsotropic(config, stage_idx, layout[2])
            self.residual_proj = nn.Linear(self.stage_dim, self.stage_dim, dtype=torch.float32)
            nn.init.zeros_(self.residual_proj.weight)
            nn.init.zeros_(self.residual_proj.bias)

    def _adapt_input(self, x: torch.Tensor) -> tuple[torch.Tensor, int]:
        orig = x.shape[-1]
        if self.input_proj is not None:
            return self.input_proj(x), orig
        if self.pad_dimension is not None:
            pad = self.pad_dimension.expand(*x.shape[:-1], -1)
            return torch.cat((x, pad), dim=-1), orig
        return x, orig

    def _adapt_output(self, x: torch.Tensor, orig: int) -> torch.Tensor:
        if self.output_proj is not None:
            return self.output_proj(x)
        if self.pad_dimension is not None:
            return x[..., :orig]
        return x

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x, orig = self._adapt_input(x)
        if self.is_innermost:
            return self._adapt_output(self.main_network(x, mask), orig)

        x = self.encoder(x, mask)
        residual = self.residual_proj(x.to(self.residual_proj.weight.dtype))
        ro = self.routing_module(x, mask)
        cx, cm = self.chunk_layer(x, ro.boundary_mask)
        cx = self.main_network(cx, cm)
        x = self.dechunk_layer(cx, ro.boundary_prob, ro.boundary_mask)
        x = (x.to(residual.dtype) * _straight_through_ones(ro.selected_probs).to(residual.dtype) + residual).to(cx.dtype)
        x = self.decoder(x, mask)
        x = x * rearrange(mask.to(x.dtype), "b l -> b l 1")
        return self._adapt_output(x, orig)


class HNetBackboneAdapter(nn.Module):
    def __init__(self, shell_dim: int, config: HNetBackboneConfig):
        super().__init__()
        root_dim = config.d_model[0]
        self.input_proj = nn.Identity() if shell_dim == root_dim else nn.Linear(shell_dim, root_dim)
        self.output_proj = nn.Identity() if shell_dim == root_dim else nn.Linear(root_dim, shell_dim)
        self.root_stage = HNetStage(config, stage_idx=0, layout=config.arch_layout)

    def forward(self, patch_vecs: torch.Tensor, patch_mask: torch.Tensor) -> torch.Tensor:
        return self.output_proj(self.root_stage(self.input_proj(patch_vecs), patch_mask))


# ── ChemPatchLLM ──────────────────────────────────────────────────────────────

class ChemPatchLLM(nn.Module):
    """Fixed routing/chunking shell with a pluggable patch-level backbone."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.boundary_threshold = config.boundary_threshold
        self.max_seq_len = config.max_seq_len
        self.byte_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embed = nn.Embedding(config.max_seq_len, config.d_model)
        self.routing = RoutingModule(config.d_model)
        self.local_encoder = LocalEncoder(config.d_model, config.local_encoder.n_heads, config.local_encoder.n_layers)
        if isinstance(config.backbone, BLTBackboneConfig):
            self.backbone = BLTBackbone(config.d_model, config.backbone)
        elif isinstance(config.backbone, HNetBackboneConfig):
            self.backbone = HNetBackboneAdapter(config.d_model, config.backbone)
        else:
            raise TypeError(f"Unsupported backbone config: {type(config.backbone)!r}")
        self.dechunk = DeChunkLayer(config.d_model, config.dechunk.headdim, config.dechunk.block_size)
        self.norm = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size)

    def forward(
        self, x: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        return_boundary_prob: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        b, l = x.shape
        pos = repeat(torch.arange(l, device=x.device), "l -> b l", b=b)
        h = self.byte_embed(x) + self.pos_embed(pos)

        prob = self.routing(h)
        hard = (prob >= self.boundary_threshold).float()
        boundary_soft = hard - prob.detach() + prob if self.training else hard
        boundary_bool = boundary_soft >= self.boundary_threshold

        if padding_mask is not None:
            boundary_bool = boundary_bool & ~padding_mask
            boundary_bool[:, 0] = ~padding_mask[:, 0]
        else:
            boundary_bool[:, 0] = True

        patch_vecs, patch_mask = self.local_encoder(h, boundary_bool)
        patch_out = self.backbone(patch_vecs, patch_mask)
        logits = self.head(self.norm(self.dechunk(patch_out, prob, boundary_bool)))

        return (logits, prob) if return_boundary_prob else logits

    @torch.no_grad()
    def boundary_probs(self, x: torch.Tensor) -> torch.Tensor:
        b, l = x.shape
        pos = repeat(torch.arange(l, device=x.device), "l -> b l", b=b)
        return self.routing(self.byte_embed(x) + self.pos_embed(pos))
