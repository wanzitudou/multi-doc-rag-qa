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


def rag_default_min_score() -> float:
    """默认阈值取自 rag_core（0.44，ROC 选点结果），避免两处各写一个数字。"""
    import rag_core as rag

    return rag.DEFAULT_MIN_SCORE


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
    rerank_cache: Path | None = None    # None → data_dir / "rerank_cache.json"

    # ---- 索引 ----
    collection: str = os.getenv("CHROMA_COLLECTION", "kb_main")
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5))
    min_score: float = field(default_factory=lambda: _env_float("MIN_SCORE", rag_default_min_score()))

    # ---- 检索策略（第三阶段）----
    # 默认纯向量：旧库 50 条 hit@1 82.5 vs 80、新库 20 条正例 10/12 vs 8/12，保持默认即最优。
    retrieval_strategy: str = os.getenv("RETRIEVAL_STRATEGY", "vector")
    # rerank 要每题多花约 950 token，默认关；打开后按 query 缓存，重复问题不再计费。
    rerank_enabled: bool = field(
        default_factory=lambda: os.getenv("RERANK_ENABLED", "0").strip().lower()
        in ("1", "true", "yes", "on")
    )
    rerank_model: str = os.getenv("RERANK_MODEL", os.getenv("LLM_MODEL", "deepseek-chat"))

    # ---- 多轮记忆（第三阶段）----
    # 开启后会把"那它呢"这类追问改写成独立问题再检索；一次改写约几十 token。
    memory_enabled: bool = field(
        default_factory=lambda: os.getenv("MEMORY_ENABLED", "1").strip().lower()
        in ("1", "true", "yes", "on")
    )
    memory_turns: int = field(default_factory=lambda: _env_int("MEMORY_TURNS", 2))

    # ---- LLM（默认值必须与 rag_core 保持一致）----
    llm_model: str = os.getenv("LLM_MODEL", os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    llm_base_url: str = os.getenv(
        "LLM_BASE_URL", os.getenv("DEEPSEEK_URL", "https://api.deepseek.com")
    ).rstrip("/")
    api_key_env: str = "DEEPSEEK_API_KEY"

    # ---- 鉴权与限流（第四阶段）----
    # 逗号分隔的 Key 列表；留空 = 不鉴权（本地开发/演示），启动时会打一条 warning
    api_keys: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            k.strip() for k in os.getenv("API_KEYS", "").split(",") if k.strip()
        )
    )
    rate_limit_rps: float = field(default_factory=lambda: _env_float("RATE_LIMIT_RPS", 5.0))
    rate_limit_burst: int = field(default_factory=lambda: _env_int("RATE_LIMIT_BURST", 10))
    # 限流只作用于"会花钱/会写盘"的接口；/health、/metrics 永远开放（给探针与监控用）
    rate_limited_paths: tuple[str, ...] = ("/ask", "/upload")

    # ---- 编码缓存（第四阶段后追加的性能项）----
    # 只缓存"单条 query"的向量：同一句话重复提问时省掉一次 17.8ms 的编码
    embed_cache_size: int = field(default_factory=lambda: _env_int("EMBED_CACHE_SIZE", 512))
    # 整段回答缓存：同问题 + 同策略 + 同知识库版本直接回放（键里带版本，上传后自动失效）
    answer_cache_enabled: bool = field(
        default_factory=lambda: os.getenv("ANSWER_CACHE_ENABLED", "1").strip().lower()
        in ("1", "true", "yes", "on")
    )
    answer_cache_size: int = field(default_factory=lambda: _env_int("ANSWER_CACHE_SIZE", 256))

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
        if self.rerank_cache is None:
            object.__setattr__(self, "rerank_cache", base / "rerank_cache.json")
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
