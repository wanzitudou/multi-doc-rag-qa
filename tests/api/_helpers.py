"""测试共用件：假编码器、假 LLM、最小 PDF 生成器、一份示例文档。

放在独立模块（而不是 conftest.py）是为了让测试文件能直接 import，
又不会和 pytest 的 conftest 机制打架。
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np


class FakeEncoder:
    """确定性假编码器：crc32(字二元组) 散列到 64 维，再做 L2 归一化。

    同样的文本得到同样的向量；字面相近的文本余弦也相近。
    足够验证"检索 / 阈值 / 增量"三件事，且不需要 95MB 权重。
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


class FakeLLM:
    """记录调用次数的假流式模型，回答固定文本。"""

    def __init__(self, chunks: tuple[str, ...] = ("根据资料，", "电池标称续航 45 天。")) -> None:
        self.chunks = chunks
        self.calls: list[str] = []

    async def __call__(self, question, hits, api_key, model, base_url):
        self.calls.append(question)
        for piece in self.chunks:
            yield piece


def make_pdf(path: Path, text: str) -> Path:
    """生成一个只有一页、含一行 ASCII 文本的最小 PDF（带正确的 xref）。

    为什么自己拼：不想为测试引入 reportlab；pypdf 只能读、不能写文本。
    """
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents 4 0 R"
        b" /Resources << /Font << /F1 5 0 R >> >> >>",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    objects[3] = (b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
                  + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode() + b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_at}\n%%EOF\n").encode()
    path.write_bytes(out)
    return path


TEST_DOC = (
    "Q1：电池能用多久？\n"
    "A1：标称续航 45 天，按每天两次、每次两分钟计算，实测偏差不超过三天。\n\n"
    "Q2：充满电要多久？\n"
    "A2：大约 4.5 小时，支持过充保护，整夜插电也没有安全问题。\n\n"
    "Q3：防水等级是多少？\n"
    "A3：IPX7，可以在一米深的水中浸泡三十分钟。"
)
