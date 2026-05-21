from pathlib import Path
import numpy as np

# Byte tokenizer 常量（H-Net 风格，vocab=256，复用高位 byte）
PAD_ID = 0
BOS_ID = 254
EOS_ID = 255
VOCAB_SIZE = 256  # raw bytes 0-255, BOS=254, EOS=255


def smiles_to_bytes(smiles: str) -> list[int]:
    """SMILES → byte 编码，BOS/EOS 复用 254/255"""
    return [BOS_ID] + list(smiles.encode("utf-8")) + [EOS_ID]


def load_smiles(path: str | Path) -> list[str]:
    """Load plain SMILES (one per line) or SMILES-GPT CSV (moltxt column)."""
    path = Path(path)
    with open(path) as f:
        first = f.readline().strip()
    if first == "moltxt":
        return load_smiles_gpt_csv(path)
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def load_smiles_gpt_csv(path: str | Path) -> list[str]:
    """Parse SMILES-GPT CSV: return full moltxt text (strip <|endoftext|>)."""
    results = []
    with open(path) as f:
        next(f)  # skip header
        for line in f:
            text = line.strip().replace("<|endoftext|>", "")
            if text:
                results.append(text)
    return results


def text_to_bytes(text: str) -> list[int]:
    """Raw UTF-8 bytes, no BOS/EOS (moltxt already has <END> terminator)."""
    return list(text.encode("utf-8"))


def train_val_split(
    smiles_list: list[str], val_ratio: float = 0.1, seed: int = 42
) -> tuple[list[str], list[str]]:
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(smiles_list))
    val_size = int(len(smiles_list) * val_ratio)
    val_idx = set(indices[:val_size].tolist())
    train = [s for i, s in enumerate(smiles_list) if i not in val_idx]
    val = [s for i, s in enumerate(smiles_list) if i in val_idx]
    return train, val
