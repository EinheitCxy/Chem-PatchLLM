CONFIG    ?= config/hnet_2stage_L.yaml
CKPT      ?= outputs/chem_patch_llm/checkpoints/chem_patch_llm_best.pt
NPROC     ?= $(shell python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo 1)
# GPU BF16 peak FLOPS (dense, no sparsity):
#   A100 SXM:  312e12   H100 SXM:  989e12   H200 SXM:  989e12
#   A800 SXM:  312e12   L40S:      362e12
#   RTX 4090:   83e12   RTX 3090:   35e12
GPU_PEAK_FLOPS ?= 312e12

.PHONY: test train train-ddp resume resume-ddp generate compare entropy data lint

test:
	uv run python -m pytest

train:
	GPU_PEAK_FLOPS=$(GPU_PEAK_FLOPS) uv run python scripts/train_chem_patch_llm.py --config $(CONFIG)

train-ddp:
	GPU_PEAK_FLOPS=$(GPU_PEAK_FLOPS) uv run torchrun --standalone --nproc_per_node=$(NPROC) scripts/train_chem_patch_llm.py --config $(CONFIG)

resume:
	GPU_PEAK_FLOPS=$(GPU_PEAK_FLOPS) uv run python scripts/train_chem_patch_llm.py --config $(CONFIG) --resume $(CKPT)

resume-ddp:
	GPU_PEAK_FLOPS=$(GPU_PEAK_FLOPS) uv run torchrun --standalone --nproc_per_node=$(NPROC) scripts/train_chem_patch_llm.py --config $(CONFIG) --resume $(CKPT)

generate:
	uv run python scripts/generate.py --checkpoint $(CKPT) --config $(CONFIG)

compare:
	uv run python scripts/compare_patching.py

entropy:
	uv run python scripts/train_entropy_model.py

data:
	uv run python scripts/prepare_data.py

lint:
	uv run python -m compileall src/ scripts/ -q
