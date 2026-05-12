# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Research project investigating **dynamic chunking for chemical sequence modeling** (Chem-PatchLLM). The core question: can entropy-driven dynamic patching replace static BPE tokenization as a better structural unit for SMILES-based chemical language models?

Currently: Step 0 complete, Step 1 (BLT baseline + entropy model) code ready. `ByteEntropyLM` and `EntropyPatcher` implemented. 46+ tests passing.

## Commands

All commands run from `Chem-PatchLLM/` using `uv`:

```bash
uv run python -m pytest              # run tests
uv run python -m pytest tests/test_boundary_annotator.py  # single test file
uv run python -m compileall .        # syntax check
uv run python scripts/prepare_data.py  # data pipeline
```

Python 3.12+ required (`.python-version: 3.12`). Using 3.12 for compatibility with blt (==3.12.*) and superbpe (<3.13).

## Architecture

Three-layer progressive research framework:

1. **Syntax Layer** — verify dynamic chunking handles SMILES syntax (bracket atoms, ring closures, branches) better than BPE
2. **Structure Layer** — check if patch boundaries align with chemical structures (functional groups, BRICS fragments)
3. **Task Layer** — evaluate downstream performance (property prediction, generation, OOD generalization)

Main technical line: **BLT** (Byte Latent Transformer) as primary backbone with entropy-driven patching. **H-Net** as end-to-end learned boundary comparison.

### Key modules

- `src/boundary_annotator.py` — SMILES syntax roles, BRICS + functional group boundary annotation
- `src/patching_strategies.py` — APE, SPE, BPE-delim, Chemistry-rule strategies + P/R/F1/IoU metrics
- `src/ngram_entropy.py` — byte-level N-gram entropy model + entropy-driven boundary
- `src/smiles_dataloader.py` — SMILES → BLT Batch format (byte encoding, patching, DataLoader)
- `src/entropy_model.py` — `ByteEntropyLM` (small causal Transformer) + `compute_smiles_entropy_profile`; shared tokenization contract for training and inference
- `src/dynamic_patcher.py` — `EntropyPatcher`: wraps a trained `ByteEntropyLM` to convert entropy profiles → patch boundary masks via threshold
- `scripts/train_entropy_model.py` — train `ByteEntropyLM` on SMILES corpus
- `scripts/train_dynamic_blt.py` — train BLT with dynamic (entropy-driven) patching
- `scripts/compare_patching.py` — compare APE/SPE/entropy/chemistry-rule boundary alignment metrics

### Reference codebases (sibling directories under `nyush/`)

- `../blt/` — Meta's Byte Latent Transformer. Key file: `bytelatent/data/patcher.py` (`patch_start_mask_from_entropy`)
- `../hnet/` — H-Net dynamic chunking. Key file: `hnet/modules/dc.py`
- `../superbpe/` — SuperBPE tokenizer research

## Research Documents

- `plan.md` — detailed execution plan, research hypotheses, experiment design (gitignored)
- `../idea.md` — thesis defense framing, innovation points, experiment groups (gitignored)
- `开题报告-final-ver.pdf` — original proposal (gitignored)

## Conventions

- Canonical SMILES as primary input; randomized SMILES and SELFIES as later extensions
- Boundary annotations use `List[bool]` masks aligned to byte positions
- All patching strategies share a common interface outputting boundary masks for fair comparison
- Experiment groups G1–G7 defined in `idea.md`; boundary alignment metrics A1–A6 defined there as well
