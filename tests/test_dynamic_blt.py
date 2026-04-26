"""
Regression tests for ChemPatchLLM backbone selection.
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dynamic_blt import ChemPatchLLM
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
