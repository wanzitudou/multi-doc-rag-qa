# 后端镜像：只跑 FastAPI（Streamlit 界面不在镜像里，按需另起）
# 四个关键点，前三个是为了"干净环境 3 分钟内能问答"，第四个是为了"改代码不要等 30 分钟"：
#   1. 先装 CPU 版 torch：默认从 PyPI 装 torch 会拉一整套 nvidia CUDA 包（+2GB）
#   2. 镜像里**预下载**向量模型：否则第一次 /ask 要现场下 95MB
#   3. 依赖先于代码复制：改业务代码只重跑最后一层（实测 6 秒）
#   4. 三个可选 build-arg：基础镜像 / torch 源 / PyPI 源。默认全走官方，
#      国内可用 `--build-arg TORCH_INDEX_URL=https://mirror.sjtu.edu.cn/pytorch-wheels/cpu`
#      把 torch 从 435 KB/s 提到 21 MB/s（实测，209MB 用 10 秒）
ARG BASE_IMAGE=python:3.12-slim
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    HF_HOME=/root/.cache/huggingface \
    DATA_DIR=/app/data \
    KNOWLEDGE_DIR=/app/knowledge_base \
    OMP_NUM_THREADS=1 \
    TOKENIZERS_PARALLELISM=false
# 上面两个线程参数是压测出来的，不是抄的（bench_api.py，2026-12-09）：
# 每次检索只编码 1 条 query（5~10 个字），让 torch 开 12 个线程反而互相抢锁：
#   默认线程数：c=8 时 24 RPS，p95 904ms
#   OMP_NUM_THREADS=1：c=8 时 69 RPS，p95 73ms
# 换句话说：小批量推理，单线程比多线程快 3 倍、尾延迟低 12 倍。

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG PIP_INDEX_URL=

WORKDIR /app

# ---- 1. 依赖层（变化最少，放最前面）----
# ${PIP_INDEX_URL:+--index-url ...} 是 sh 的条件展开：留空时等于不传，默认仍走官方 PyPI
# --mount=type=cache：把 pip 的 wheel 缓存挂到 BuildKit 缓存里。
#   它只加速"第二次及以后"的构建（换依赖、换基础镜像时不用重下），不会进镜像体积。
#   首次构建的瓶颈是网络，缓存帮不上——那是 torch 源要解决的问题。
COPY requirements-core.txt requirements-api.txt requirements.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip ${PIP_INDEX_URL:+--index-url "$PIP_INDEX_URL"} \
 && pip install --index-url "$TORCH_INDEX_URL" torch \
 && pip install -r requirements.txt -r requirements-api.txt ${PIP_INDEX_URL:+--index-url "$PIP_INDEX_URL"}

# ---- 2. 预下载模型（让容器启动即可用）----
RUN python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('BAAI/bge-small-zh-v1.5'); print('模型已预热')"

# ---- 2.5 运行期离线：权重已经在镜像里，不该再联网 ----
# 实测（2026-12-09）：不设这个开关时，容器每次启动都要向 huggingface 校验
# 一堆附属文件（additional_chat_templates / video_preprocessor_config 等）；
# 网络一抖就 5×重试，启动从 25 秒变成几分钟，healthcheck 直接红。
# 设成 1 后：只读本地缓存，启动 20 秒级且稳定。
# 要换模型：重新构建（构建阶段仍可联网下载），或临时 -e HF_HUB_OFFLINE=0。
ENV HF_HUB_OFFLINE=1

# ---- 3. 代码层（经常变，放最后）----
COPY api/ ./api/
COPY rag_core.py retrieval.py hybrid_retrieval.py llm_rerank.py ./
COPY knowledge_base/ ./knowledge_base/

# 向量库与历史落在 /app/data，由 compose 挂卷持久化
RUN mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); print('ok')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
