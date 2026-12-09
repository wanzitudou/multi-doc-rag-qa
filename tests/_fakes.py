"""跨层共用的测试替身。

放这里而不是 tests/api/_helpers.py，是因为第三阶段的核心检索测试也要用它，
不能让核心测试去 import api 测试包。
"""

from __future__ import annotations

import zlib

import numpy as np


class FakeEncoder:
    """确定性假编码器：crc32(字二元组) 散列到 64 维，再做 L2 归一化。

    同样的文本得到同样的向量；字面相近的文本余弦也相近。
    足够验证"检索 / 阈值 / 增量 / 策略切换"，且不需要 95MB 权重。
    """

    dim = 64

    def encode(self, texts, normalize_embeddings=False, show_progress_bar=False, **kwargs):
        vectors = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            for i in range(len(text) - 1):
                key = text[i:i + 2].encode("utf-8", "ignore")
                vec[zlib.crc32(key) % self.dim] += 1.0
            norm = float(np.linalg.norm(vec))
            vectors.append(vec / norm if norm else vec)
        return np.stack(vectors) if vectors else np.zeros((0, self.dim), dtype=np.float32)
