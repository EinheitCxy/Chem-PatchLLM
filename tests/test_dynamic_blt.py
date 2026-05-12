"""
Regression tests for ChemPatchLLM backbone selection.
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dynamic_blt import (
    ChemPatchLLM,
    HNetAttentionMixer,
    HNetRoutingModule,
    _straight_through_ones,
)
from src.experiment_config import load_experiment_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _sample_inputs():
    x = torch.tensor(
        [
            [254, ord("C"), ord("C"), ord("O"), 255, 0, 0],
            [254, ord("N"), ord("C"), ord("l"), 255, 0, 0],
        ],
        dtype=torch.long,
    )
    padding_mask = x.eq(0)
    return x, padding_mask


def test_forward_with_blt_backbone():
    config = load_experiment_config(PROJECT_ROOT / "config" / "blt_1stage_L.yaml")
    model = ChemPatchLLM(config.model)
    x, padding_mask = _sample_inputs()

    logits = model(x, padding_mask=padding_mask)

    assert logits.shape == (2, 7, config.model.vocab_size)


def test_forward_with_hnet_backbone():
    config = load_experiment_config(PROJECT_ROOT / "config" / "hnet_1stage_L.yaml")
    model = ChemPatchLLM(config.model)
    x, padding_mask = _sample_inputs()

    logits, boundary_prob = model(
        x,
        padding_mask=padding_mask,
        return_boundary_prob=True,
    )

    assert logits.shape == (2, 7, config.model.vocab_size)
    assert boundary_prob.shape == (2, 7)


def test_hnet_2stage_backbone_builds_recursive_stages():
    config = load_experiment_config(PROJECT_ROOT / "config" / "hnet_2stage_L.yaml")
    model = ChemPatchLLM(config.model)

    root = model.backbone.root_stage

    assert root.is_innermost is False
    assert root.main_network.is_innermost is False
    assert root.main_network.main_network.is_innermost is True


def test_hnet_backbone_respects_block_type_and_case():
    config = load_experiment_config(PROJECT_ROOT / "config" / "hnet_2stage_L.yaml")
    model = ChemPatchLLM(config.model)

    root = model.backbone.root_stage
    inner = root.main_network
    deepest = inner.main_network

    assert [block.arch_type for block in root.encoder.blocks] == ["m", "m", "m", "m"]
    assert [block.arch_type for block in inner.encoder.blocks] == ["T", "m", "m", "m", "m"]
    assert [block.arch_type for block in inner.decoder.blocks] == ["m", "m", "m", "m", "T"]
    assert [block.arch_type for block in deepest.main_network.blocks] == ["T"] * 8

    assert root.encoder.blocks[0].uses_mlp is False
    assert inner.encoder.blocks[0].uses_mlp is True


def test_hnet_backbone_supports_all_layout_block_kinds(tmp_path: Path):
    config_path = tmp_path / "mixed_hnet.yaml"
    config_path.write_text(
        "\n".join(
            [
                "experiment:",
                "  name: mixed_hnet",
                "model:",
                "  d_model: 32",
                "  max_seq_len: 32",
                "  dechunk:",
                "    headdim: 16",
                "  backbone:",
                "    type: hnet",
                "    arch_layout: [\"T1\", [\"M1\"], \"t2\"]",
                "    d_model: [32, 32]",
                "    d_intermediate: [64, 64]",
                "    attn_cfg:",
                "      num_heads: [4, 4]",
                "      rotary_emb_dim: [8, 8]",
                "      window_size: [-1, -1]",
                "    ssm_cfg:",
                "      chunk_size: 64",
                "      d_conv: 4",
                "      d_state: 32",
                "      expand: 2",
                "train:",
                "  batch_size: 2",
            ]
        )
    )

    config = load_experiment_config(config_path)
    model = ChemPatchLLM(config.model)
    x, padding_mask = _sample_inputs()

    logits = model(x, padding_mask=padding_mask)

    root = model.backbone.root_stage
    assert [block.arch_type for block in root.encoder.blocks] == ["T"]
    assert [block.arch_type for block in root.main_network.main_network.blocks] == ["M"]
    assert [block.arch_type for block in root.decoder.blocks] == ["t", "t"]
    assert root.encoder.blocks[0].uses_mlp is True
    assert root.main_network.main_network.blocks[0].uses_mlp is True
    assert root.decoder.blocks[0].uses_mlp is False
    assert logits.shape == (2, 7, config.model.vocab_size)


def test_hnet_routing_tie_does_not_create_boundary():
    routing = HNetRoutingModule(d_model=2)
    hidden_states = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    mask = torch.ones(1, 2, dtype=torch.bool)

    output = routing(hidden_states, mask)

    assert torch.equal(output.boundary_mask, torch.tensor([[True, False]]))


def test_straight_through_gate_is_forward_identity():
    probs = torch.tensor([[0.2], [0.8]], requires_grad=True)
    upstream = torch.tensor([[3.0], [5.0]])

    gated = _straight_through_ones(probs)
    loss = (gated * upstream).sum()
    loss.backward()

    assert torch.allclose(gated, torch.ones_like(probs))
    assert torch.allclose(probs.grad, upstream)


def test_hnet_attention_rotary_changes_output():
    torch.manual_seed(0)
    hidden_states = torch.randn(2, 5, 16)
    mask = torch.ones(2, 5, dtype=torch.bool)
    base = HNetAttentionMixer(
        d_model=16,
        num_heads=4,
        window_size=-1,
        rotary_emb_dim=0,
    )
    rotary = HNetAttentionMixer(
        d_model=16,
        num_heads=4,
        window_size=-1,
        rotary_emb_dim=8,
    )
    rotary.load_state_dict(base.state_dict())

    base_out = base(hidden_states, mask)
    rotary_out = rotary(hidden_states, mask)

    assert not torch.allclose(base_out, rotary_out)


def test_hnet_attention_accepts_odd_rotary_dim():
    hidden_states = torch.randn(1, 4, 16)
    mask = torch.ones(1, 4, dtype=torch.bool)
    mixer = HNetAttentionMixer(
        d_model=16,
        num_heads=4,
        window_size=-1,
        rotary_emb_dim=3,
    )

    out = mixer(hidden_states, mask)

    assert out.shape == hidden_states.shape
