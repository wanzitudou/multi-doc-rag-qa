"""RAG 项目的 HTTP 后端（FastAPI）。

这一层只做"薄封装"：检索仍然走 `rag_core`（切块 / 余弦 / 拒答语义一字不差），
这里新增的是**接口、落盘、增量更新、文档解析**四件事。
`api/` 与 Streamlit 界面互不影响：不装 chromadb/fastapi 也能继续跑 streamlit。
"""
