"""
entropy_model unit tests under the simplified raw-byte tokenizer contract.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.entropy_model import (
    collate_entropy_batch,
    smiles_entropy_from_output_entropies,
    smiles_lm_inputs_and_targets,
    smiles_lm_token_sequence,
)
from src.smiles_dataloader import BOS_ID, EOS_ID, PAD_ID


class TestSmilesLmTokenSequence:
    def test_raw_byte_encoding(self):
        tokens = smiles_lm_token_sequence("CO")
        assert tokens == [BOS_ID, ord("C"), ord("O"), EOS_ID]


class TestSmilesLmInputsAndTargets:
    def test_autoregressive_shift(self):
        x, y = smiles_lm_inputs_and_targets("CO")
        assert x == [BOS_ID, ord("C"), ord("O")]
        assert y == [ord("C"), ord("O"), EOS_ID]

    def test_max_seq_len_truncates_input_side(self):
        x, y = smiles_lm_inputs_and_targets("CCO", max_seq_len=2)
        assert len(x) == 2
        assert len(y) == 2
        assert x[0] == BOS_ID
        assert y[0] == ord("C")


class TestCollateEntropyBatch:
    def test_pads_with_pad_id_and_mask(self):
        batch = collate_entropy_batch(["CO", "C"], max_seq_len=8)
        assert batch is not None
        x, y, mask = batch
        assert x.shape == y.shape == mask.shape
        assert x[1, -1].item() == PAD_ID
        assert mask[1, -1].item() == 0.0


class TestSmilesEntropyFromOutputEntropies:
    def test_maps_first_n_outputs_to_smiles_positions(self):
        entropies = [0.1, 0.2, 0.3, 0.4]
        assert smiles_entropy_from_output_entropies(entropies, 3) == [0.1, 0.2, 0.3]

    def test_empty_smiles_returns_empty_profile(self):
        assert smiles_entropy_from_output_entropies([0.1, 0.2], 0) == []
