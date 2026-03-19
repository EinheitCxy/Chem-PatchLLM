# Repository Guidelines

## Project Structure & Module Organization

This repository is a research codebase for chemical sequence modeling with dynamic chunking. Organize work by responsibility, not by experiment snapshot.

- `src/`: reusable Python modules. Current core modules include syntax/chemistry boundary annotation, patching strategies, entropy modeling, and SMILES dataloading.
- `scripts/`: entry points for reproducible workflows such as data preparation, byte-level statistics, visualization, baseline training, and evaluation.
- `tests/`: `pytest` suite. Test files must follow `test_*.py`.
- `data/`: local research data, including `zinc250k_raw.txt` and `zinc250k_canonical.txt`.
- `outputs/`: generated figures, metrics, and checkpoints.
- `README.md`, `plan.md`, `todo.md`, `record.md`: project overview, research framing, execution checklist, and change history.

Keep one-off analysis out of `src/`. If logic is reusable across scripts, move it into a module and import it from there.

## Architecture Overview

The current workflow is:

1. `scripts/prepare_data.py` prepares canonical SMILES data.
2. `src/boundary_annotator.py` builds syntax, BRICS, and functional-group boundary masks.
3. `src/patching_strategies.py` defines comparable boundary strategies.
4. `src/ngram_entropy.py` provides a lightweight entropy proxy before full neural entropy models.
5. `scripts/visualize_boundaries.py` and `scripts/byte_stats.py` generate the main Step 0 analyses.
6. `scripts/train_baseline.py` and `scripts/eval_baseline.py` cover the current baseline training/evaluation path.

When adding features, preserve this split: data prep -> reusable modules -> runnable scripts -> tests.

## Build, Test, and Development Commands

Run from `Chem-PatchLLM/`.

- `uv sync`: install dependencies from `pyproject.toml` and `uv.lock`.
- `uv run python -m pytest`: run the full test suite.
- `uv run python -m pytest tests/test_boundary_annotator.py`: run one test file.
- `uv run python -m compileall src scripts tests`: quick syntax check.
- `uv run python scripts/prepare_data.py`: download and canonicalize ZINC250K.
- `uv run python scripts/byte_stats.py`: generate byte-level statistics plots.
- `uv run python scripts/visualize_boundaries.py`: compare boundary strategies and export figures.
- `uv run python scripts/train_baseline.py`: train the current baseline model.
- `uv run python scripts/eval_baseline.py`: evaluate a saved baseline run.

Prefer `uv run ...` for all Python execution so the environment stays consistent.

## Coding Style & Naming Conventions

- Target Python `>=3.12`.
- Use 4-space indentation and PEP 8 style.
- Prefer `snake_case` for files, functions, and variables.
- Keep modules focused: one clear responsibility per file.
- Add short docstrings for scripts and research utilities.
- Use explicit function names such as `syntax_boundary_mask` or `evaluate_strategy`; avoid vague names like `process` or `handle`.
- Keep scripts orchestration-only. Parsing, scoring, batching, and masking logic belong in `src/`.

There is no dedicated formatter config yet. Write clean PEP 8 code and avoid introducing extra tooling unless the project adopts it consistently.

## Testing Guidelines

Use `pytest`. Add tests for any new parsing, preprocessing, or boundary logic.

- Place tests in `tests/`.
- Name files `test_<module>.py`.
- Prefer small deterministic cases, for example short SMILES strings with known boundaries.
- If a script changes data shape or output files, add at least one module-level regression test where practical.
- For chemistry-aware logic, test both valid and invalid SMILES.
- For metrics and masks, assert lengths, key boundary positions, and edge cases such as empty input.

Do not rely only on visual inspection of plots; back new behavior with assertions where possible.

## Commit & Pull Request Guidelines

History is still minimal, so use short imperative commits with a prefix:

- `feat: add entropy baseline`
- `fix: correct BRICS boundary mapping`
- `docs: update research plan`

PRs should include:

- a brief problem statement,
- the main files changed,
- commands run for validation,
- notes on any new data, outputs, or checkpoints,
- updated docs if workflow or behavior changed.

Keep PRs narrow. Do not mix research notes, data changes, and core module refactors unless they are tightly coupled.

## Data & Output Hygiene

Do not commit secrets, tokens, or large untracked datasets. Generated analysis should go into `outputs/` only when it is reproducible and worth preserving. Temporary notebooks, scratch plots, and debug dumps should stay out of the repository.

If a script creates a new tracked artifact or data dependency, document it in `README.md` so future contributors can reproduce the result without guessing.
