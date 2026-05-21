from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "config"


@dataclass
class LocalEncoderConfig:
    n_heads: int = 4
    n_layers: int = 2


@dataclass
class DechunkConfig:
    headdim: int = 32
    block_size: int = 256


@dataclass
class SSMConfig:
    chunk_size: int = 256
    d_conv: int = 4
    d_state: int = 128
    expand: int = 2


@dataclass
class AttnConfig:
    num_heads: list[int] = field(default_factory=list)
    rotary_emb_dim: list[int] = field(default_factory=list)
    window_size: list[int] = field(default_factory=list)


@dataclass
class BLTBackboneConfig:
    type: str
    variant: str | None = None
    d_model: int = 0
    n_layers: int = 4
    n_heads: int = 4
    dim_feedforward: int | None = None
    dropout: float = 0.0


@dataclass
class HNetBackboneConfig:
    type: str
    variant: str | None = None
    arch_layout: list[Any] = field(default_factory=list)
    d_model: list[int] = field(default_factory=list)
    d_intermediate: list[int] = field(default_factory=list)
    vocab_size: int = 256
    ssm_cfg: SSMConfig = field(default_factory=SSMConfig)
    attn_cfg: AttnConfig = field(default_factory=AttnConfig)
    tie_embeddings: bool = False


BackboneConfig = BLTBackboneConfig | HNetBackboneConfig


@dataclass
class ModelConfig:
    d_model: int
    max_seq_len: int
    vocab_size: int = 256
    boundary_threshold: float = 0.5
    local_encoder: LocalEncoderConfig = field(default_factory=LocalEncoderConfig)
    dechunk: DechunkConfig = field(default_factory=DechunkConfig)
    backbone: BackboneConfig | None = None


@dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    target_compression: float = 4.0
    lb_coeff: float = 0.01
    seed: int = 42
    device: str = "cuda"
    stop_flops: float = 0.0  # stop training when total_flops >= stop_flops (0 = disabled)
    eval_interval: int = 1000  # evaluate every N steps


@dataclass
class DataConfig:
    path: str = "data/zinc250k_canonical.txt"
    val_ratio: float = 0.1
    max_samples: int = 0


@dataclass
class WandbConfig:
    enabled: bool = False
    project: str = "chem-patch-llm"
    entity: str = ""
    tags: list[str] = field(default_factory=list)


@dataclass
class OutputConfig:
    run_name: str = "chem_patch_llm"
    checkpoint_dir: str = "outputs/chem_patch_llm/checkpoints"
    history_file: str = "outputs/chem_patch_llm/history.json"
    train_flops_per_byte: float = 0.0  # MFLOPs/byte, from config comment


@dataclass
class ExperimentMeta:
    name: str


@dataclass
class ExperimentConfig:
    experiment: ExperimentMeta
    model: ModelConfig
    train: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _resolve_variant_path(variant: str) -> Path:
    candidate = Path(variant)
    if candidate.suffix:
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        return candidate.resolve()
    return (CONFIG_DIR / f"{variant}.yaml").resolve()


def _load_yaml(path: Path, visited: set[Path] | None = None) -> dict[str, Any]:
    visited = visited or set()
    resolved = path.resolve()
    if resolved in visited:
        raise ValueError(f"Recursive config variant reference detected at {resolved}")
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")

    visited.add(resolved)
    data = yaml.safe_load(resolved.read_text()) or {}
    backbone_data = data.get("model", {}).get("backbone", {})
    variant = backbone_data.get("variant")
    if variant:
        variant_path = _resolve_variant_path(variant)
        if variant_path != resolved:
            base_data = _load_yaml(variant_path, visited)
            data = _deep_merge(base_data, data)
    return data


def _stage_count(arch_layout: Any) -> int:
    if isinstance(arch_layout, str):
        return 1
    if isinstance(arch_layout, list):
        if len(arch_layout) == 1:
            return _stage_count(arch_layout[0])
        if len(arch_layout) == 3:
            return 1 + _stage_count(arch_layout[1])
    raise ValueError(f"Invalid HNet arch_layout: {arch_layout!r}")


def _validate_stage_value(name: str, value: Any, n_stages: int) -> None:
    if isinstance(value, list) and len(value) != n_stages:
        raise ValueError(
            f"HNet backbone {name} length must match arch_layout stages"
        )


def _parse_backbone_config(raw: dict[str, Any]) -> BackboneConfig:
    backbone_type = raw.get("type")
    if backbone_type == "blt":
        config = BLTBackboneConfig(
            type="blt",
            variant=raw.get("variant"),
            d_model=int(raw.get("d_model", 0)),
            n_layers=int(raw.get("n_layers", 4)),
            n_heads=int(raw.get("n_heads", 4)),
            dim_feedforward=raw.get("dim_feedforward"),
            dropout=float(raw.get("dropout", 0.0)),
        )
        if config.d_model <= 0:
            raise ValueError("BLT backbone requires a positive backbone.d_model")
        if config.n_layers <= 0 or config.n_heads <= 0:
            raise ValueError("BLT backbone requires positive n_layers and n_heads")
        return config

    if backbone_type == "hnet":
        config = HNetBackboneConfig(
            type="hnet",
            variant=raw.get("variant"),
            arch_layout=raw.get("arch_layout", []),
            d_model=[int(value) for value in raw.get("d_model", [])],
            d_intermediate=[int(value) for value in raw.get("d_intermediate", [])],
            vocab_size=int(raw.get("vocab_size", 256)),
            ssm_cfg=SSMConfig(**raw.get("ssm_cfg", {})),
            attn_cfg=AttnConfig(**raw.get("attn_cfg", {})),
            tie_embeddings=bool(raw.get("tie_embeddings", False)),
        )
        n_stages = _stage_count(config.arch_layout)
        if len(config.d_model) != n_stages:
            raise ValueError("HNet backbone d_model length must match arch_layout stages")
        if len(config.d_intermediate) != n_stages:
            raise ValueError(
                "HNet backbone d_intermediate length must match arch_layout stages"
            )
        _validate_stage_value("attn_cfg.num_heads", config.attn_cfg.num_heads, n_stages)
        _validate_stage_value(
            "attn_cfg.rotary_emb_dim",
            config.attn_cfg.rotary_emb_dim,
            n_stages,
        )
        _validate_stage_value(
            "attn_cfg.window_size",
            config.attn_cfg.window_size,
            n_stages,
        )
        _validate_stage_value("ssm_cfg.chunk_size", config.ssm_cfg.chunk_size, n_stages)
        _validate_stage_value("ssm_cfg.d_conv", config.ssm_cfg.d_conv, n_stages)
        _validate_stage_value("ssm_cfg.d_state", config.ssm_cfg.d_state, n_stages)
        _validate_stage_value("ssm_cfg.expand", config.ssm_cfg.expand, n_stages)
        return config

    raise ValueError(f"Unsupported backbone type: {backbone_type}")


def _parse_model_config(raw: dict[str, Any]) -> ModelConfig:
    backbone_raw = raw.get("backbone", {})
    config = ModelConfig(
        d_model=int(raw["d_model"]),
        max_seq_len=int(raw["max_seq_len"]),
        vocab_size=int(raw.get("vocab_size", 256)),
        boundary_threshold=float(raw.get("boundary_threshold", 0.5)),
        local_encoder=LocalEncoderConfig(**raw.get("local_encoder", {})),
        dechunk=DechunkConfig(**raw.get("dechunk", {})),
        backbone=_parse_backbone_config(backbone_raw),
    )
    if config.d_model <= 0 or config.max_seq_len <= 0:
        raise ValueError("model.d_model and model.max_seq_len must be positive")
    if config.d_model % config.local_encoder.n_heads != 0:
        raise ValueError("model.d_model must be divisible by local_encoder.n_heads")
    if config.dechunk.headdim <= 0 or config.d_model % config.dechunk.headdim != 0:
        raise ValueError(
            "model.d_model must be divisible by model.dechunk.headdim"
        )
    return config


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = _load_yaml(Path(path))
    experiment_raw = raw.get("experiment", {})
    model_raw = raw.get("model")
    if model_raw is None:
        raise ValueError("Config must define a model section")

    config = ExperimentConfig(
        experiment=ExperimentMeta(
            name=str(experiment_raw.get("name", Path(path).stem))
        ),
        model=_parse_model_config(model_raw),
        train=TrainConfig(**raw.get("train", {})),
        data=DataConfig(**raw.get("data", {})),
        output=OutputConfig(**raw.get("output", {})),
        wandb=WandbConfig(**raw.get("wandb", {})),
    )
    return config


def experiment_config_to_dict(config: ExperimentConfig) -> dict[str, Any]:
    return asdict(config)
