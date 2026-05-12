"""
Chem-PatchLLM: routing + local chunk encoder + pluggable patch backbone.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.experiment_config import BLTBackboneConfig, HNetBackboneConfig, ModelConfig

from einops import rearrange, repeat
from flash_attn import flash_attn_qkvpacked_func
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from mamba_ssm.modules.mamba2 import Mamba2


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


def _stage_value(value, stage_idx: int):
    if isinstance(value, list):
        return value[stage_idx]
    return value


def _parse_hnet_layout(layout: str) -> list[str]:
    pieces = re.findall(r"([mMtT])(\d+)", layout)
    if not pieces:
        raise ValueError(f"Unable to parse HNet layout string: {layout}")
    blocks: list[str] = []
    for block_type, count_str in pieces:
        blocks.extend([block_type] * int(count_str))
    return blocks


def _default_headdim(d_model: int) -> int:
    for candidate in (32, 16, 8, 4, 2, 1):
        if d_model % candidate == 0:
            return candidate
    return 1


class _StraightThroughOnes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


def _straight_through_ones(x: torch.Tensor) -> torch.Tensor:
    return _StraightThroughOnes.apply(x)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_intermediate: int):
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_intermediate * 2)
        self.out_proj = nn.Linear(d_intermediate, d_model)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate, value = self.in_proj(hidden_states).chunk(2, dim=-1)
        return self.out_proj(F.silu(gate) * value)


class HNetAttentionMixer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        window_size: int,
        rotary_emb_dim: int,
    ):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("HNet attention requires d_model divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.window_size = window_size
        effective_rotary_dim = max(0, min(rotary_emb_dim, self.head_dim))
        self.rotary_emb_dim = effective_rotary_dim - (effective_rotary_dim % 2)
        self.qkv_proj = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x_even = x[..., ::2]
        x_odd = x[..., 1::2]
        return torch.stack((-x_odd, x_even), dim=-1).flatten(-2)

    def _apply_rotary(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rotary_emb_dim == 0:
            return q, k

        seq_len = q.size(-2)
        device = q.device
        inv_freq = 1.0 / (
            10000
            ** (
                torch.arange(
                    0,
                    self.rotary_emb_dim,
                    2,
                    device=device,
                    dtype=torch.float32,
                )
                / self.rotary_emb_dim
            )
        )
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        cos = freqs.cos().repeat_interleave(2, dim=-1).to(dtype=q.dtype)
        sin = freqs.sin().repeat_interleave(2, dim=-1).to(dtype=q.dtype)
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            rotated = x[..., : self.rotary_emb_dim]
            rotated = rotated * cos + self._rotate_half(rotated) * sin
            return torch.cat((rotated, x[..., self.rotary_emb_dim :]), dim=-1)

        return rotate(q), rotate(k)

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states)
        # reshape to (B, L, 3, H, D) for flash_attn
        qkv = qkv.view(batch_size, seq_len, 3, self.num_heads, self.head_dim)

        if self.rotary_emb_dim > 0:
            q = qkv[:, :, 0].transpose(1, 2)  # (B, H, L, D)
            k = qkv[:, :, 1].transpose(1, 2)
            q, k = self._apply_rotary(q, k)
            qkv[:, :, 0] = q.transpose(1, 2)
            qkv[:, :, 1] = k.transpose(1, 2)

        orig_dtype = hidden_states.dtype
        qkv_fa = qkv.to(torch.bfloat16)
        window = (self.window_size, -1) if self.window_size >= 0 else (-1, -1)
        out = flash_attn_qkvpacked_func(
            qkv_fa,
            causal=True,
            window_size=window,
        ).to(orig_dtype)  # (B, L, H, D)

        out = out.contiguous().view(batch_size, seq_len, -1)
        out = self.out_proj(out)
        if mask is not None:
            out = out * mask.unsqueeze(-1).to(out.dtype)
        return out


class HNetSSMMixer(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_state: int,
        d_conv: int,
        expand: int,
    ):
        super().__init__()
        self.d_conv = d_conv
        if Mamba2 is not None:
            self.mixer = Mamba2(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            self.fallback = None
            return

        inner_dim = max(d_model * expand, d_state)
        self.mixer = None
        self.in_proj = nn.Linear(d_model, inner_dim * 2)
        self.depthwise = nn.Conv1d(
            inner_dim,
            inner_dim,
            kernel_size=d_conv,
            groups=inner_dim,
            padding=0,
        )
        self.out_proj = nn.Linear(inner_dim, d_model)

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.mixer is not None:
            return self.mixer(hidden_states)

        if mask is not None:
            hidden_states = hidden_states * mask.unsqueeze(-1).to(hidden_states.dtype)
        gate, value = self.in_proj(hidden_states).chunk(2, dim=-1)
        hidden_states = F.silu(gate) * value
        hidden_states = hidden_states.transpose(1, 2)
        hidden_states = F.pad(hidden_states, (self.d_conv - 1, 0))
        hidden_states = self.depthwise(hidden_states)
        hidden_states = hidden_states.transpose(1, 2)
        return self.out_proj(hidden_states)


class HNetBlock(nn.Module):
    def __init__(
        self,
        arch_type: str,
        d_model: int,
        d_intermediate: int,
        num_heads: int,
        window_size: int,
        rotary_emb_dim: int,
        ssm_cfg: dict[str, int],
    ):
        super().__init__()
        self.arch_type = arch_type
        self.uses_mlp = arch_type in ("T", "M")
        self.norm1 = nn.LayerNorm(d_model)
        if arch_type in ("t", "T"):
            self.mixer = HNetAttentionMixer(
                d_model,
                num_heads,
                window_size,
                rotary_emb_dim,
            )
        elif arch_type in ("m", "M"):
            self.mixer = HNetSSMMixer(
                d_model=d_model,
                d_state=ssm_cfg["d_state"],
                d_conv=ssm_cfg["d_conv"],
                expand=ssm_cfg["expand"],
            )
        else:
            raise ValueError(f"Unsupported HNet block type: {arch_type}")

        if self.uses_mlp:
            self.norm2 = nn.LayerNorm(d_model)
            self.mlp = SwiGLU(d_model, d_intermediate or d_model * 4)
        else:
            self.norm2 = None
            self.mlp = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.mixer(self.norm1(hidden_states), mask)
        hidden_states = hidden_states + residual
        if self.mlp is not None:
            residual = hidden_states
            hidden_states = self.mlp(self.norm2(hidden_states))
            hidden_states = hidden_states + residual
        if mask is not None:
            hidden_states = hidden_states * mask.unsqueeze(-1).to(hidden_states.dtype)
        return hidden_states


class HNetIsotropic(nn.Module):
    def __init__(self, config: HNetBackboneConfig, stage_idx: int, layout: str):
        super().__init__()
        stage_dim = config.d_model[stage_idx]
        num_heads = _stage_value(config.attn_cfg.num_heads, stage_idx)
        window_size = _stage_value(config.attn_cfg.window_size, stage_idx)
        rotary_emb_dim = _stage_value(config.attn_cfg.rotary_emb_dim, stage_idx)
        ssm_cfg = {
            "d_state": _stage_value(config.ssm_cfg.d_state, stage_idx),
            "d_conv": _stage_value(config.ssm_cfg.d_conv, stage_idx),
            "expand": _stage_value(config.ssm_cfg.expand, stage_idx),
        }
        d_intermediate = config.d_intermediate[stage_idx]
        self.blocks = nn.ModuleList(
            [
                HNetBlock(
                    arch_type=arch_type,
                    d_model=stage_dim,
                    d_intermediate=d_intermediate,
                    num_heads=num_heads,
                    window_size=window_size,
                    rotary_emb_dim=rotary_emb_dim,
                    ssm_cfg=ssm_cfg,
                )
                for arch_type in _parse_hnet_layout(layout)
            ]
        )
        self.final_norm = nn.LayerNorm(stage_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states, mask)
        hidden_states = self.final_norm(hidden_states)
        if mask is not None:
            hidden_states = hidden_states * mask.unsqueeze(-1).to(hidden_states.dtype)
        return hidden_states


@dataclass
class HNetRoutingOutput:
    boundary_prob: torch.Tensor
    boundary_mask: torch.Tensor
    selected_probs: torch.Tensor


class HNetRoutingModule(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.routing = RoutingModule(d_model)

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor,
    ) -> HNetRoutingOutput:
        boundary_prob = self.routing(hidden_states)
        boundary_mask = (boundary_prob > 0.5) & mask
        boundary_mask[:, 0] = mask[:, 0]
        selected_probs = torch.where(boundary_mask, boundary_prob, 1.0 - boundary_prob)
        selected_probs = selected_probs.unsqueeze(-1)
        return HNetRoutingOutput(
            boundary_prob=boundary_prob,
            boundary_mask=boundary_mask,
            selected_probs=selected_probs,
        )


class HNetChunkLayer(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        boundary_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = boundary_mask.sum(dim=-1)
        next_len = int(num_tokens.max().item())
        seq_len = hidden_states.shape[1]
        device = hidden_states.device
        token_idx = (
            torch.arange(seq_len, device=device)[None, :] + (~boundary_mask).long() * seq_len
        )
        sorted_idx = torch.argsort(token_idx, dim=1)
        compact = torch.gather(
            hidden_states,
            dim=1,
            index=sorted_idx[:, :next_len, None].expand(-1, -1, hidden_states.shape[-1]),
        )
        compact_mask = torch.arange(next_len, device=device)[None, :] < num_tokens[:, None]
        return compact, compact_mask


class HNetStage(nn.Module):
    def __init__(self, config: HNetBackboneConfig, stage_idx: int, layout):
        super().__init__()
        self.stage_idx = stage_idx
        self.layout = layout
        self.stage_dim = config.d_model[stage_idx]
        self.is_innermost = len(layout) == 1

        if stage_idx == 0:
            self.input_proj = None
            self.output_proj = None
            self.pad_dimension = None
        else:
            prev_dim = config.d_model[stage_idx - 1]
            if self.stage_dim > prev_dim:
                self.pad_dimension = nn.Parameter(torch.zeros(self.stage_dim - prev_dim))
                self.input_proj = None
                self.output_proj = None
            elif self.stage_dim < prev_dim:
                self.input_proj = nn.Linear(prev_dim, self.stage_dim)
                self.output_proj = nn.Linear(self.stage_dim, prev_dim)
                self.pad_dimension = None
            else:
                self.input_proj = None
                self.output_proj = None
                self.pad_dimension = None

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

    def _adapt_input(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, int]:
        original_dim = hidden_states.shape[-1]
        if self.input_proj is not None:
            return self.input_proj(hidden_states), original_dim
        if self.pad_dimension is not None:
            pad = self.pad_dimension.expand(hidden_states.shape[:-1] + (-1,))
            return torch.cat((hidden_states, pad), dim=-1), original_dim
        return hidden_states, original_dim

    def _adapt_output(self, hidden_states: torch.Tensor, original_dim: int) -> torch.Tensor:
        if self.output_proj is not None:
            return self.output_proj(hidden_states)
        if self.pad_dimension is not None:
            return hidden_states[..., :original_dim]
        return hidden_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states, original_dim = self._adapt_input(hidden_states)

        if self.is_innermost:
            hidden_states = self.main_network(hidden_states, mask)
            return self._adapt_output(hidden_states, original_dim)

        hidden_states = self.encoder(hidden_states, mask)
        residual = self.residual_proj(
            hidden_states.to(self.residual_proj.weight.dtype)
        )
        routing_output = self.routing_module(hidden_states, mask)
        chunked_hidden, chunked_mask = self.chunk_layer(
            hidden_states,
            routing_output.boundary_mask,
        )
        chunked_hidden = self.main_network(chunked_hidden, chunked_mask)
        hidden_states = self.dechunk_layer(
            chunked_hidden,
            routing_output.boundary_prob,
            routing_output.boundary_mask,
        )
        hidden_states = (
            hidden_states.to(residual.dtype)
            * _straight_through_ones(routing_output.selected_probs).to(residual.dtype)
            + residual
        ).to(chunked_hidden.dtype)
        hidden_states = self.decoder(hidden_states, mask)
        hidden_states = hidden_states * mask.unsqueeze(-1).to(hidden_states.dtype)
        return self._adapt_output(hidden_states, original_dim)


class HNetBackboneAdapter(nn.Module):
    """
    Recursive HNet-style patch backbone over the patch sequence.
    """

    def __init__(self, shell_dim: int, config: HNetBackboneConfig):
        super().__init__()
        root_dim = config.d_model[0]
        self.input_proj = (
            nn.Identity() if shell_dim == root_dim else nn.Linear(shell_dim, root_dim)
        )
        self.output_proj = (
            nn.Identity() if shell_dim == root_dim else nn.Linear(root_dim, shell_dim)
        )
        self.root_stage = HNetStage(config, stage_idx=0, layout=config.arch_layout)

    def forward(self, patch_vecs: torch.Tensor, patch_mask: torch.Tensor) -> torch.Tensor:
        hidden_states = self.input_proj(patch_vecs)
        hidden_states = self.root_stage(hidden_states, patch_mask)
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

        if not patch_states.is_cuda:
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
