"""网页入口的冒烟测试：确保 app.py 能渲染出来，不会一打开就抛异常。

用 Streamlit 官方的 AppTest 在进程内跑脚本，不需要起服务器、不需要下载向量模型
（模型只在点"提问"时才加载）。
"""

from pathlib import Path

from streamlit.testing.v1 import AppTest

import rag_core as rag

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_app_renders_without_exception():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()

    assert not at.exception
    assert [t.value for t in at.title] == ["多文档智能问答"]
    # 侧边栏两个核心参数要按默认值出现，说明配置没被写死
    assert [s.value for s in at.slider] == [rag.DEFAULT_TOP_K, rag.DEFAULT_MIN_SCORE]


def test_empty_question_is_rejected():
    """空问题不该触达检索，直接在界面上提示。"""
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.button[0].click().run()
    assert not at.exception
    assert any("请先输入一个问题" in w.value for w in at.warning)
