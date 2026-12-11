"""Streamlit 网页版：多文档知识库问答（带引用溯源与低分拒答）。

运行：streamlit run app.py
UI 只管展示，检索与生成逻辑都在 rag_core.py 里。
"""

from __future__ import annotations

import glob
import os

import streamlit as st

import rag_core as rag
from retrieval import Retriever

st.set_page_config(page_title="多文档智能问答", page_icon="📚", layout="centered")


# ---------------- 缓存 ----------------
@st.cache_resource(show_spinner=False)
def get_index(fingerprint: str, size: int, overlap: int, pack_until: int) -> rag.Index:
    """模型 + 切块 + 向量矩阵一起缓存：这是一次性重活，只做一次。

    第一个参数 `fingerprint` 看起来没用，但它是缓存键的一部分：
    知识库文件变了 → 指纹变 → Streamlit 认为这是"另一次调用" → 自动重建索引。
    没有它的话，改了文档还得手动重启才能生效。
    """
    model = rag.load_model()
    return rag.build_index_from_folder(model, rag.KNOWLEDGE_DIR, size, overlap, pack_until)


@st.cache_resource(show_spinner=False)
def get_retriever(fingerprint: str, size: int, overlap: int, pack_until: int) -> Retriever:
    """检索策略层：向量索引 + （按需）BM25 索引一起缓存。

    放在 `get_index` 外面而不是里面，是因为 BM25 只有在选 hybrid 时才需要建，
    这类"懒加载"不该让默认的纯向量路径多付一份内存和时间。
    """
    return Retriever(get_index(fingerprint, size, overlap, pack_until))


def get_api_key() -> str | None:
    """优先 Streamlit Secrets（部署用），退回 .env / 环境变量（本地用）。"""
    try:
        if "DEEPSEEK_API_KEY" in st.secrets:
            return st.secrets["DEEPSEEK_API_KEY"]
    except Exception:
        pass
    from dotenv import load_dotenv

    load_dotenv()
    return os.getenv("DEEPSEEK_API_KEY")


# ---------------- 页面（先渲染快的部分）----------------
st.title("多文档智能问答")
st.caption("答案只来自 `knowledge_base/` 里的资料，并标注引用来源；相似度太低时直接拒答，不调用大模型。")

with st.sidebar:
    st.subheader("检索设置")
    top_k = st.slider("召回片段数", 1, 10, rag.DEFAULT_TOP_K,
                      help="送给大模型参考的片段数量，越多越不容易漏，但上下文更长。")
    min_score = st.slider("相似度阈值", 0.0, 1.0,
                          float(os.getenv("MIN_SCORE", rag.DEFAULT_MIN_SCORE)), 0.01,
                          help="最高相似度低于该值时直接拒答，避免把无关内容喂给模型。")
    strategy = st.selectbox(
        "检索策略",
        options=["vector", "hybrid"],
        index=0,
        format_func=lambda s: "向量（默认）" if s == "vector" else "混合（向量 + BM25）",
        help="hybrid 会额外建 BM25 索引，专有名词/型号更容易命中；"
             "旧库 50 条上它比纯向量略低（hit@1 80% vs 82.5%），"
             "新库 20 条正例也没赢（8/12 vs 10/12），所以默认不开。",
    )
    show_sources = st.toggle("显示检索来源", value=True)
    st.divider()
    st.caption(f"向量模型：`{rag.ACTIVE_EMBED_MODEL}`")
    st.caption(f"切块：{rag.CHUNK_SIZE} 字 / 重叠 {rag.CHUNK_OVERLAP} 字")
    if rag.ACTIVE_EMBED_MODEL != rag.EMBED_MODEL:
        st.warning(
            f"中文模型 `{rag.EMBED_MODEL}` 没加载成功，当前在用英文兜底模型，"
            "检索质量会明显下降（只适合演示）。",
            icon=":material/warning:",
        )

    kb_files = sorted(glob.glob(os.path.join(rag.KNOWLEDGE_DIR, "*.txt")))
    fingerprint = rag.knowledge_fingerprint(rag.KNOWLEDGE_DIR)
    with st.expander("知识库文件"):
        if kb_files:
            for path in kb_files:
                st.caption(f"· {os.path.basename(path)}")
            st.caption(f"共 {len(kb_files)} 个文件，指纹 `{fingerprint}`")
        else:
            st.caption(f"`{rag.KNOWLEDGE_DIR}/` 里还没有 .txt 文件。")

    if not get_api_key():
        st.warning("未检测到 DEEPSEEK_API_KEY，将无法生成回答。", icon=":material/key_off:")

with st.form("ask", border=True):
    question = st.text_input("你的问题", placeholder="例如：FastAPI 里 Depends 是干什么的？")
    submitted = st.form_submit_button("提问", icon=":material/search:", type="primary")

st.caption("可以试试：FastAPI 里 Depends 是干什么的 / Dify 工作流怎么接入大模型 / Python 里 *args 和 **kwargs 有什么区别 / Dify 自托管怎么用 Docker 启动")

answer_slot = st.container()

# ---------------- 慢活放在最后 ----------------
if submitted:
    q = question.strip()
    if not q:
        answer_slot.warning("请先输入一个问题。", icon=":material/edit:")
    else:
        with st.spinner("正在检索…首次运行需要加载向量模型，大约 20 秒。"):
            index = get_index(fingerprint, rag.CHUNK_SIZE, rag.CHUNK_OVERLAP, rag.PACK_UNTIL)
            result = get_retriever(
                fingerprint, rag.CHUNK_SIZE, rag.CHUNK_OVERLAP, rag.PACK_UNTIL
            ).search(q, top_k=top_k, min_score=min_score, strategy=strategy)
            hits, refused = result.hits, result.refused

        if not index.chunks:
            # 空知识库：以前这里会走到下面的 hits[0] 而抛 IndexError，页面直接红屏
            with answer_slot.container(border=True):
                st.error(
                    f"`{rag.KNOWLEDGE_DIR}/` 里没有读到任何片段，暂时无法回答。"
                    "放一份 .txt 进去，刷新页面即可重建索引（缓存指纹会变）。",
                    icon=":material/folder_off:",
                )
        elif refused:
            with answer_slot.container(border=True):
                st.markdown(rag.REFUSAL)
            if hits:
                st.caption(
                    f"最高相似度 {hits[0].score:.3f} 低于阈值 {min_score:.2f}，"
                    f"已跳过模型调用（省下一次 API 费用）。"
                )
            else:
                st.caption("没有召回任何片段，直接拒答，未调用模型。")
        else:
            with st.spinner("正在生成回答…"):
                answer = rag.generate(q, hits, get_api_key())
            with answer_slot.container(border=True):
                st.markdown(answer)

        if show_sources and hits:
            st.subheader("检索来源")
            st.dataframe(
                [
                    {
                        "出处": f"{h.chunk.source} #{h.chunk.index + 1}",
                        "相似度": round(h.score, 3),
                        "片段": h.chunk.text[:70].replace("\n", " "),
                    }
                    for h in hits
                ],
                column_config={
                    "相似度": st.column_config.ProgressColumn(
                        "相似度", min_value=0.0, max_value=1.0, format="%.3f"
                    ),
                    "出处": st.column_config.TextColumn("出处", width="small"),
                },
                hide_index=True,
            )
