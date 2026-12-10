"""API 测试的 fixture：临时数据目录 + 假编码器/假 LLM + TestClient。

原则：**不下载 95MB 向量模型、不打真 API、不连外网**。
Chroma 用的是真实实现（写到 tmp_path），因为"落盘"本身就是要验证的东西。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.cache import CachedEncoder  # noqa: E402
from api.cache import CachedEncoder  # noqa: E402
from api.main import create_app  # noqa: E402
from api.registry import Registry  # noqa: E402
from api.runtime import Runtime, empty_index  # noqa: E402
from api.settings import Settings  # noqa: E402
from api.storage import VectorStore  # noqa: E402
from retrieval import Retriever  # noqa: E402
from tests.api._helpers import TEST_DOC, FakeEncoder, FakeLLM  # noqa: E402


@pytest.fixture()
def runtime(tmp_path: Path) -> Runtime:
    settings = Settings(
        data_dir=tmp_path / "data",
        knowledge_dir=tmp_path / "knowledge",
        collection="kb_test",
        top_k=5,
        min_score=0.0,          # 默认关阈值，个别用例自己调
        # 指向一个不存在的环境变量 → settings.api_key 恒为 None，
        # 改写/生成都不会真的发请求（生成走 FakeLLM，改写直接原样返回）
        api_key_env="TEST_NO_SUCH_KEY",
    )
    # 与生产一致：真模型外面套一层 CachedEncoder（这里是假模型，缓存逻辑相同）
    encoder = CachedEncoder(FakeEncoder(), max_entries=64)
    store = VectorStore(settings.chroma_dir, collection=settings.collection)
    registry = Registry(settings.db_path)
    return Runtime(
        settings=settings,
        encoder=encoder,
        store=store,
        registry=registry,
        retriever=Retriever(empty_index(encoder), strategy="vector"),
        llm_stream=FakeLLM(),
    )


@pytest.fixture()
def client(runtime: Runtime) -> TestClient:
    app = create_app(runtime_factory=lambda: runtime, settings=runtime.settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def doc_file(tmp_path: Path) -> Path:
    path = tmp_path / "手册.txt"
    path.write_text(TEST_DOC, encoding="utf-8")
    return path
