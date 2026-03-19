"""
ZINC250K 数据准备脚本
- 下载 ZINC250K 数据集
- RDKit canonical 化 + 过滤无效 SMILES
- 输出 data/zinc250k_canonical.txt
"""

from pathlib import Path
from urllib.request import urlretrieve

from rdkit import Chem
from tqdm import tqdm

# ZINC250K（JT-VAE 版本，每行一个 SMILES）
ZINC250K_URL = "https://raw.githubusercontent.com/wengong-jin/icml18-jtnn/master/data/zinc/all.txt"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_FILE = DATA_DIR / "zinc250k_raw.txt"
OUTPUT_FILE = DATA_DIR / "zinc250k_canonical.txt"


def download_zinc250k():
    """下载 ZINC250K 文件"""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_FILE.exists():
        print(f"已存在原始文件: {RAW_FILE}")
        return
    print("正在下载 ZINC250K ...")
    urlretrieve(ZINC250K_URL, RAW_FILE)
    print(f"下载完成: {RAW_FILE}")


def canonicalize_and_filter():
    """读取文件，canonical 化 SMILES，过滤无效分子"""
    with open(RAW_FILE) as f:
        smiles_list = [line.strip() for line in f if line.strip()]

    print(f"原始 SMILES 数量: {len(smiles_list)}")

    canonical = []
    invalid_count = 0
    for smi in tqdm(smiles_list, desc="Canonicalizing"):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            invalid_count += 1
            continue
        can_smi = Chem.MolToSmiles(mol, canonical=True)
        if can_smi:
            canonical.append(can_smi)
        else:
            invalid_count += 1

    # 去重
    unique = sorted(set(canonical))
    print(f"有效 SMILES: {len(canonical)}, 无效: {invalid_count}, 去重后: {len(unique)}")

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w") as f:
        for smi in unique:
            f.write(smi + "\n")
    print(f"输出: {OUTPUT_FILE}")


def main():
    download_zinc250k()
    canonicalize_and_filter()


if __name__ == "__main__":
    main()
