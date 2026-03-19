"""
Byte-level N-gram 条件熵模型

- 训练 byte-level N-gram 模型（默认 5-gram）
- 计算每个位置的条件熵 H(x_t | x_{t-n+1}...x_{t-1})
- 复用 BLT 的 entropy threshold 逻辑生成 entropy-driven 边界
- 提供 entropy profile 可视化数据
"""

import math
from collections import Counter, defaultdict


class ByteNgramModel:
    """
    Byte-level N-gram 语言模型。
    用于计算每个位置的条件熵，作为神经 entropy model 的轻量代理。
    """

    def __init__(self, n: int = 5):
        self.n = n
        # context -> next_byte -> count
        self.counts: dict[tuple[int, ...], Counter] = defaultdict(Counter)
        self.context_totals: dict[tuple[int, ...], int] = defaultdict(int)
        self._trained = False

    def train(self, smiles_list: list[str]):
        """在 SMILES 语料上训练 N-gram 模型"""
        for smi in smiles_list:
            byte_seq = list(smi.encode("utf-8"))
            # 添加 padding
            padded = [0] * (self.n - 1) + byte_seq
            for i in range(len(byte_seq)):
                context = tuple(padded[i : i + self.n - 1])
                next_byte = padded[i + self.n - 1]
                self.counts[context][next_byte] += 1
                self.context_totals[context] += 1
        self._trained = True

    def conditional_entropy_at(self, context: tuple[int, ...]) -> float:
        """计算给定 context 的条件熵 H(X | context)"""
        total = self.context_totals.get(context, 0)
        if total == 0:
            return math.log(256)  # 最大熵（均匀分布）

        h = 0.0
        for count in self.counts[context].values():
            p = count / total
            if p > 0:
                h -= p * math.log(p)
        return h

    def entropy_profile(self, smiles: str) -> list[float]:
        """
        计算 SMILES 每个字节位置的条件熵。
        返回长度等于 len(smiles) 的 float 列表。
        """
        byte_seq = list(smiles.encode("utf-8"))
        padded = [0] * (self.n - 1) + byte_seq
        entropies = []
        for i in range(len(byte_seq)):
            context = tuple(padded[i : i + self.n - 1])
            entropies.append(self.conditional_entropy_at(context))
        return entropies

    def entropy_boundary_mask(
        self,
        smiles: str,
        threshold: float = 1.335,
        monotonicity: bool = False,
        threshold_add: float = 0.0,
    ) -> list[bool]:
        """
        基于条件熵生成 boundary mask。
        复用 BLT 的 entropy threshold 逻辑：
        - 默认模式：entropy > threshold 的位置标记为边界
        - monotonicity 模式：要求 entropy 上升且超过阈值
        """
        entropies = self.entropy_profile(smiles)
        n = len(entropies)
        if n == 0:
            return []

        mask = [False] * n
        mask[0] = True  # 第一个位置总是边界

        if monotonicity:
            # BLT global + monotonicity 模式
            for i in range(1, n):
                diff = entropies[i] - entropies[i - 1]
                if diff > threshold_add and entropies[i] > threshold and not mask[i - 1]:
                    mask[i] = True
        else:
            # 简单阈值模式
            for i in range(1, n):
                if entropies[i] > threshold:
                    mask[i] = True

        return mask

    def adaptive_entropy_boundary_mask(
        self,
        smiles: str,
        target_patch_size: float = 4.5,
    ) -> list[bool]:
        """
        自适应 entropy 边界：选择 top-k 高熵位置作为边界。
        k = len(smiles) / target_patch_size，复用 BLT 的 topk 策略。
        """
        entropies = self.entropy_profile(smiles)
        n = len(entropies)
        if n == 0:
            return []

        k = max(1, round(n / target_patch_size))
        # 选择 top-k 高熵位置
        indices = sorted(range(n), key=lambda i: entropies[i], reverse=True)[:k]
        mask = [False] * n
        mask[0] = True
        for idx in indices:
            mask[idx] = True
        return mask

    def get_stats(self) -> dict:
        """返回模型统计信息"""
        total_contexts = len(self.counts)
        total_ngrams = sum(self.context_totals.values())
        return {
            "n": self.n,
            "unique_contexts": total_contexts,
            "total_ngrams": total_ngrams,
            "trained": self._trained,
        }
