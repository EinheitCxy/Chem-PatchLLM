"""
experiment_config tests for the new YAML-driven model/training flow.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.experiment_config import load_experiment_config


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_loads_named_hnet_variant():
    config = load_experiment_config(PROJECT_ROOT / "config" / "hnet_1stage_L.yaml")

    assert config.experiment.name == "hnet_1stage_L"
    assert config.model.backbone.type == "hnet"
    assert config.model.backbone.arch_layout == ["m4", ["T6"], "m4"]
    assert config.model.backbone.d_model == [64, 96]


def test_local_config_overrides_variant(tmp_path: Path):
    config_path = tmp_path / "custom_hnet.yaml"
    config_path.write_text(
        "\n".join(
            [
                "experiment:",
                "  name: custom_hnet",
                "model:",
                "  d_model: 48",
                "  max_seq_len: 32",
                "  dechunk:",
                "    headdim: 16",
                "  backbone:",
                "    type: hnet",
                "    variant: hnet_1stage_L",
                "    arch_layout: [\"m4\", [\"T2\"], \"m4\"]",
                "    d_model: [48, 72]",
                "    d_intermediate: [0, 144]",
                "    attn_cfg:",
                "      num_heads: [4, 6]",
                "train:",
                "  batch_size: 2",
            ]
        )
    )

    config = load_experiment_config(config_path)

    assert config.experiment.name == "custom_hnet"
    assert config.model.d_model == 48
    assert config.model.backbone.arch_layout == ["m4", ["T2"], "m4"]
    assert config.model.backbone.d_model == [48, 72]
    assert config.train.batch_size == 2


def test_rejects_unknown_backbone_type(tmp_path: Path):
    config_path = tmp_path / "broken.yaml"
    config_path.write_text(
        "\n".join(
            [
                "experiment:",
                "  name: broken",
                "model:",
                "  d_model: 32",
                "  max_seq_len: 16",
                "  backbone:",
                "    type: mystery",
                "train:",
                "  batch_size: 2",
            ]
        )
    )

    with pytest.raises(ValueError, match="Unsupported backbone type"):
        load_experiment_config(config_path)
