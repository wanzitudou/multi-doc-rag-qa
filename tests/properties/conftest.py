"""属性测试的公共夹具：与 tests/api 的夹具同构，但独立一份，避免属性测试依赖 api 测试包。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api.cache import CachedEncoder  # noqa: E402
from api.main import create_app  # noqa: E402
from api.registry import Registry  # noqa: E402
from api.runtime import Runtime, empty_index  # noqa: E402
from api.settings import Settings  # noqa: E402
from api.storage import VectorStore  # noqa: E402
from retrieval import Retriever  # noqa: E402
from tests._fakes import FakeEncoder  # noqa: E402
from tests.api._helpers import FakeLLM  # noqa: E402


@pytest.fixture()
def runtime(tmp_path: Path) -> Runtime:
    settings = Settings(
        data_dir=tmp_path / "data",
        knowledge_dir=tmp_path / "knowledge",
        collection="kb_prop",
        top_k=5,
        min_score=0.0,
        api_key_env="TEST_NO_SUCH_KEY",      # 属性测试绝不联网
    )
    encoder = CachedEncoder(FakeEncoder(), max_entries=64)
    return Runtime(
        settings=settings,
        encoder=encoder,
        store=VectorStore(settings.chroma_dir, collection=settings.collection),
        registry=Registry(settings.db_path),
        retriever=Retriever(empty_index(encoder), strategy="vector"),
        answer_cache=__import__("api.cache", fromlist=["AnswerCache"]).AnswerCache(64),
        llm_stream=FakeLLM(),
    )


@pytest.fixture()
def client(runtime: Runtime):
    app = create_app(runtime_factory=lambda: runtime, settings=runtime.settings)
    with TestClient(app) as c:
        yield c
