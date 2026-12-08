# 后端镜像：只跑 FastAPI（Streamlit 界面不在镜像里，按需另起）
# 关键点有三个，都是为了"干净环境 3 分钟内能问答"：
#   1. 先装 CPU 版 torch：默认从 PyPI 装 torch 会拉一整套 nvidia CUDA 包（+2GB，构建 5 分钟起）
#   2. 镜像里**预下载**向量模型：否则第一次 /ask 要现场下 95MB，3 分钟就超了
#   3. 依赖先于代码复制：改业务代码不会触发重装 torch
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    HF_HOME=/root/.cache/huggingface \
    DATA_DIR=/app/data \
    KNOWLEDGE_DIR=/app/knowledge_base

WORKDIR /app

# ---- 1. 依赖层（变化最少，放最前面）----
COPY requirements-core.txt requirements-api.txt requirements.txt ./
RUN pip install --upgrade pip \
 && pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r requirements.txt -r requirements-api.txt

# ---- 2. 预下载模型（让容器启动即可用）----
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('BAAI/bge-small-zh-v1.5'); print('模型已预热')"

# ---- 3. 代码层（经常变，放最后）----
COPY api/ ./api/
COPY rag_core.py ./
COPY knowledge_base/ ./knowledge_base/

# 向量库与历史落在 /app/data，由 compose 挂卷持久化
RUN mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); print('ok')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
