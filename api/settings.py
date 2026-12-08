"""API 配置：全部来自环境变量，默认值都是"本机能直接跑起来"。

为什么单独一个文件：接口层需要一堆路径和模型名，散落在各处就没法在测试里整体替换。
这里只做"读环境变量 + 落成不可变对象"，不做任何 IO。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, ""))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, ""))
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    # ---- 路径 ----
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("DATA_DIR", "data")))
    knowledge_dir: Path = field(
        default_factory=lambda: Path(os.getenv("KNOWLEDGE_DIR", "knowledge_base"))
    )
    chroma_dir: Path | None = None      # None → data_dir / "chroma"
    db_path: Path | None = None         # None → data_dir / "app.db"
    upload_dir: Path | None = None      # None → data_dir / "uploads"

    # ---- 索引 ----
    collection: str = os.getenv("CHROMA_COLLECTION", "kb_main")
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5))
    min_score: float = field(default_factory=lambda: _env_float("MIN_SCORE", 0.40))

    # ---- LLM（默认值必须与 rag_core 保持一致）----
    llm_model: str = os.getenv("LLM_MODEL", os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    llm_base_url: str = os.getenv(
        "LLM_BASE_URL", os.getenv("DEEPSEEK_URL", "https://api.deepseek.com")
    ).rstrip("/")
    api_key_env: str = "DEEPSEEK_API_KEY"

    # ---- 上传限制（不是鉴权，是输入校验）----
    allowed_suffixes: tuple[str, ...] = (".txt", ".md", ".pdf")
    max_upload_mb: int = field(default_factory=lambda: _env_int("MAX_UPLOAD_MB", 10))

    def __post_init__(self) -> None:
        base = self.data_dir
        if self.chroma_dir is None:
            object.__setattr__(self, "chroma_dir", base / "chroma")
        if self.db_path is None:
            object.__setattr__(self, "db_path", base / "app.db")
        if self.upload_dir is None:
            object.__setattr__(self, "upload_dir", base / "uploads")
        for path in (self.data_dir, self.chroma_dir, self.upload_dir, self.db_path.parent):
            Path(path).mkdir(parents=True, exist_ok=True)

    @property
    def api_key(self) -> str | None:
        return os.getenv(self.api_key_env)


def load_settings() -> Settings:
    """读一次 .env（如果存在），再产出配置。定义在函数里是为了 import 时不产生副作用。"""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    return Settings()
