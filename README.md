# 📚 多文档智能问答系统（RAG 实现）

**在线演示**：<https://pythonpractice-srkm9uft3jnda4bqmj3ebw.streamlit.app/>

> 2026-12-07 实测可用（匿名访问，无需登录）：问"电池能用多久"能给出带 `[1][2]` 引用的回答；
> 问"今天天气怎么样"会拒答并显示"最高相似度 0.391 低于阈值 0.40，已跳过模型调用"。
> Streamlit 免费版闲置会休眠，**首次打开需要 30–60 秒唤醒**，属正常现象。

> 一个**不依赖 RAG 框架、检索内核全部手写**的本地知识库问答系统：自动扫描 `knowledge_base/` 下的文档，用中文向量模型检索最相关的片段，调用大模型生成**带引用来源**的回答；相似度不足时**直接拒答**，不浪费一次 API 调用。

核心是自己写的那部分：切块 → 编码 → 余弦相似度召回 → 拼装带来源编号的 Prompt，没有 LangChain / FAISS / Chroma。

---

## ✨ 亮点

| 亮点 | 说明 |
|---|---|
| 🇨🇳 **中文向量模型** | `BAAI/bge-small-zh-v1.5`（512 维），替换英文模型后检索 hit@5 从 33% → 100% |
| 📊 **评测驱动调参** | 自带 `eval_retrieval.py`（15 条评测问题 + 4 条负样本），切块参数和拒答阈值都是比出来的，不是拍脑袋定的 |
| 🔗 **引用溯源** | 每个片段带 `文件名 #序号`，Prompt 要求模型标注 `[1][2]`，界面同步展示来源与相似度 |
| 🚫 **低分拒答** | 最高相似度低于阈值时直接返回「资料中未找到」，不调用大模型（省钱 + 压幻觉） |
| ⚡ **双层缓存** | `@st.cache_resource` 缓存模型与向量矩阵，二次提问免去 90MB 模型重载；缓存键含知识库指纹，换文档不用重启 |
| 🧩 **逻辑与 UI 分离** | 检索/生成全在 `rag_core.py`，网页版与命令行版共用同一套逻辑 |

---

## 📁 项目结构

```
.
├── rag_core.py                       # ⭐ 核心：切块 / 编码 / 检索 / 生成（无 UI，可单独测试）
├── app.py                            # Streamlit 网页版（带来源面板与阈值滑块）
├── rag_folder.py                     # 命令行版（支持 --ask 单次提问）
├── eval_retrieval.py                 # V4 检索评测：15 条问题 + 4 条负样本
├── eval_retrieval_v5.py              # V5 检索评测：40 正 + 10 负，支持 hybrid 模式
├── eval_llm_rerank.py                # V5 实验：向量召回 + LLM 重排/可答性判断
├── hybrid_retrieval.py               # V5 可选：BM25 + 向量 RRF 融合（默认不启用）
├── llm_rerank.py                     # V5 可选：LLM 重排 + answerable 判断（默认不启用）
├── knowledge_base/                   # 知识库：放 .txt 就会被自动读入
│   ├── 产品手册.txt                   #   智净X3 完整产品手册（约 3100 字）
│   ├── 公司介绍.txt                   #   品牌背景 / 发展历程 / 核心优势
│   ├── 常见问题.txt                   #   20 条高频 FAQ
│   └── 智净X3产品推销话术.txt           #   导购 / 直播 / 朋友圈话术
├── api/                              # ⭐ 第二阶段：FastAPI 后端（不影响 Streamlit 版）
│   ├── main.py                        #   应用工厂 create_app（测试可注入假模型）
│   ├── routers/                       #   docs / chat / health 三组路由
│   ├── storage.py                     #   Chroma 适配层（距离→相似度换算就在这）
│   ├── ingest.py                      #   解析（txt/md/pdf）→ 切块 → 编码 → 增量入库
│   ├── registry.py                    #   SQLite：文档登记表 + 问答历史
│   └── runtime.py                     #   编码器 + 向量库 + 内存索引 的组合体
├── tests/                            # 46 个测试：31 个核心 + 15 个 API（不装 torch 也能跑）
│   └── api/                           #   TestClient + 真 Chroma + 假编码器
├── eval_results/                      # 评测结果 JSON（*cache*.json 不入库）
├── product_manual.txt                # 历史遗留：V1 单文档版的知识库（保留作对比）
├── requirements.txt                  # 完整依赖（含 sentence-transformers / torch）
├── requirements-core.txt             # 核心依赖：单测与 CI 只装这一份，1 分钟内跑完
├── requirements-api.txt              # 后端依赖：fastapi / chromadb / pypdf（Streamlit 不装）
├── Dockerfile                        # 后端镜像（CPU 版 torch + 预下载模型）
├── docker-compose.yml                # 一把起：API + 向量库卷 + 模型缓存卷
├── .env.example                      # 配置模板，复制成 .env 后填 Key
├── .github/workflows/ci.yml          # CI：Python 3.11/3.12 上跑单测与知识库冒烟
├── .devcontainer/                    # GitHub Codespaces 配置（自动装依赖并启动 Streamlit）
└── LICENSE                           # MIT
```

---

## ⚙️ 技术栈

| 环节 | 选型 | 说明 |
|---|---|---|
| 文本向量化 | `sentence-transformers` + `BAAI/bge-small-zh-v1.5` | 512 维，本地 CPU 运行，首次约 95MB |
| 相似度检索 | `numpy` 手写余弦相似度 | 向量先 L2 归一化，点积即余弦，`argsort` 取 top-k |
| 大模型 | DeepSeek API（`deepseek-chat`） | OpenAI 兼容的 ChatCompletions 接口；实测 `deepseek-chat` 是非思考版（≈0.7s/57 token），`deepseek-v4-flash` 默认带思考过程（≈1.1s/143 token），RAG 摘要不需要，故选前者 |
| Web 框架 | Streamlit | `cache_resource` 缓存模型、`st.form` 合并交互、`ProgressColumn` 展示相似度 |
| 后端（第二阶段） | FastAPI + Chroma + SQLite | 三组路由 + SSE 流式；Chroma 负责向量落盘，SQLite 存文档登记与问答历史 |
| 评测 | `eval_retrieval.py` | 关键词匹配做弱标签，不依赖模型打分，结果稳定可复现 |

---

## 🧠 它是怎么工作的

```
① 切块   按段落/编号/表格行拿到结构块 → 不足 90 字才与相邻块合并 → 目标 200 字
         目标不是硬上限：一整句超长时整句保留（实测 78 段里 7 段 >200 字，最长 249 字）；
         相邻片段重叠 12~40 字（取上一段尾部并裁到整行起点）
         每个片段记下出处（文件名 + 序号），这是引用溯源的基础
② 编码   bge-small-zh-v1.5 把每个片段编码成 512 维向量并 L2 归一化 → 矩阵 (N, 512)
③ 提问   问题同样编码成 512 维向量
④ 检索   矩阵 @ 问题向量 = 每个片段的余弦相似度 → 取 top-k（默认 5）
⑤ 判定   最高分 < 阈值（默认 0.40）→ 直接拒答，不进第 ⑥ 步
⑥ 生成   Prompt = 人设 + 带编号的参考资料 + 问题 → DeepSeek → 答案（含 [1][2] 引用）
```

对应代码：`rag_core.py` 的 `split_text` / `load_chunks` / `build_index` / `search` / `build_prompt` / `generate`。

---

## 📊 参数是怎么定的（不是拍脑袋）

### 1）先把评测集建起来

`eval_retrieval.py` 里有 15 条"问题 → 标准答案关键词"（关键词直接取自原文，如 `45天`、`540次`、`4.5小时`），
外加 4 条知识库里根本没有的问题用来测拒答。跑一次不到 30 秒，所以每次改参数都能立刻看到涨跌。

### 2）切块参数：比了 4 组

| 方案 | 段数 | 平均字数 | hit@1 | hit@3 | hit@5 |
|---|---|---|---|---|---|
| A 尺寸优先 300/50 | 36 | 244 | 67% | 93% | 100% |
| B 结构优先 300/50 | 60 | 165 | 60% | 93% | 93% |
| **C 结构优先 200/40（采用）** | **78** | **130** | **80%** | **93%** | **100%** |
| D 结构优先 400/60 | 54 | 186 | 73% | 87% | 87% |

结论：片段越小、越贴着文档原有结构（一条 FAQ 就是一段），top-1 越准；但太小会让上下文不完整，
所以最终定在 **200 字上限 + 40 字重叠 + 不足 90 字才合并**。

### 3）模型 vs 切块：2×2 消融，看谁贡献大

| 组合 | hit@1 | hit@5 | 相关/无关分数间隔 |
|---|---|---|---|
| 旧切块 + all-MiniLM-L6-v2（原始方案） | 20% | 33% | **-0.273** ❌ |
| 新切块 + all-MiniLM-L6-v2 | 13% | 60% | **-0.255** ❌ |
| 旧切块 + bge-small-zh-v1.5 | 47% | 93% | +0.056 ✅ |
| **新切块 + bge-small-zh-v1.5（现行）** | **80%** | **100%** | +0.015 ✅ |

两个结论：

1. **模型是主要矛盾**（hit@5 +60 个百分点）。英文模型下无论怎么切块，"相关性分数间隔"都是负的
   —— 无关问题的分数比相关问题还高，阈值根本无法设。
2. **切块是次要但必要的**（+27 个百分点），且它把 top-1 命中率从 47% 抬到 80%，直接决定来源面板准不准。

### 4）拒答阈值

- 相关问题 top-1 分数：最低 0.438，平均 0.674
- 无关问题 top-1 分数：最高 0.422，平均 0.374

两类之间只隔着 0.016，取中点 0.43 属于"极限设置"，容易误伤；最终取 **0.40**（偏保守，宁可多问一次模型也别误拒）。
实测：4 条无关问题拦下 3 条，15 条相关问题 0 误拦。

**但这个结论只在"4 条负样本"下成立。** 扩到 50 条（40 正 + 10 负）之后就露馅了：
同样的 0.40 只拦下 **3/10** 个负样本，而且负样本最高分 0.647 已经高于正样本最低分 0.438 ——
两类分数区间重叠，单一阈值根本分不开。所以 0.40 只能讲成"偏保守的折中"，
不能讲成"可靠的拒答"；真正的解法见 V5 里的 LLM 可答性判断实验。

---

## 🧪 运行效果

<img width="939" height="1116" alt="image" src="https://github.com/user-attachments/assets/e77174cc-d14c-4904-a1cd-836146a268ab" />


**示例一：能答的问题（真实运行输出，top_k=5）**

```text
问题：电池能用多久？
检索：[1] 0.708 产品手册.txt #10  «完全充电时间：约 4.5小时…»
      [2] 0.684 产品手册.txt #9   «使用敏感呵护模式 → 续航可延长至 50天左右…»
      [3] 0.671 产品手册.txt #11  «…三年内电池衰减可忽略不计…»
      [4] 0.653 常见问题.txt #5   «…剩余电量＜15%，还能用约 5~6 次…»
      [5] 0.613 产品手册.txt #8   «标称续航：45天（每天使用2次，每次2分钟…）»

回答：这题得拆成两问看：一次充电能撑多久，以及电池本身能"服役"多久。
- 日常标准模式：标称续航 **45天**（按每天使用2次、每次2分钟算）[5]。
- 开深层抛光模式：续航约 **38~40天**[5]；敏感呵护模式可延长到 **50天左右**[2][5]。
- 充电时间：完全充电约 **4.5小时**，支持过充保护，整夜插电无风险[1][2][4]。
- 电池整体寿命：按 3 年计算总充电次数约 **80~90次**，远低于设计上限 500 次[1][3]。
- 低电量提醒：红灯闪烁表示剩余电量 **＜15%**，还能用约 **5~6次**[2][4]。
```

注意这个例子里 top-1 是「充电时间」片段，真正回答"能用多久"的 45 天那条排在第 5 ——
**top-1 命中率 80% 就是这么来的**，这类"同一主题散落在多段"的问题正是需要 rerank 的场景（见「已知限制」）。

**示例二：资料里没有的问题（直接拒答，不烧钱）**

```text
问题：今天天气怎么样
检索：最高相似度 0.357 < 阈值 0.40
输出：哎呀，我翻遍了手册也没找到这个问题的答案，要不您换个问法试试？
      （未调用大模型，省下一次 API 调用）
```

---

## 🔧 快速开始

```bash
# 环境：Python 3.11+（本机 3.11 / 3.12 实装验证；线上 Streamlit Cloud 跑 3.14，已实测可用）
#       numpy 用区间约束 (>=2.2,<3)：3.11 解析到 2.2.6，3.14 自动选带 wheel 的版本，
#       精确钉死会导致新 Python 上没有 wheel、退化为源码编译（实测会卡十几分钟）
pip install -r requirements.txt

# 配置 Key：复制模板再填真实值（.env 已被 .gitignore 排除，不会被提交）
# Windows 直接手动复制一份 .env.example 改名为 .env
cp .env.example .env
#   然后编辑 .env：DEEPSEEK_API_KEY=sk-你的真实Key

streamlit run app.py                        # 网页版
python rag_folder.py                         # 命令行交互
python rag_folder.py --ask "电池能用多久"     # 只问一次
python eval_retrieval_v5.py --verbose        # 50 条评测，看 hit@1/hit@5
python eval_retrieval_v5.py --size 150 --pack-until 70   # 试别的切块参数
pytest -q                                    # 单元测试（假模型，不需要下载向量模型）
```

> 国内网络：`rag_core.py` 顶部已设置 `HF_ENDPOINT=https://hf-mirror.com`，首次下载模型走镜像。
> 首次运行会拉取约 **95MB** 的向量模型（`BAAI/bge-small-zh-v1.5`），之后本地缓存；
> **没有 API Key 也能用**——能检索、能看到来源和相似度，只是生成回答那一步会提示配置 Key。

**一键跑起来（两种）**：仓库自带 `.devcontainer/`，在 GitHub 页面点 `Code → Codespaces`
会自动装依赖并启动 Streamlit（端口 8501）；也可以直接 `streamlit run app.py`。
在线演示见页首链接。

---

## 🧩 HTTP 接口（第二阶段：FastAPI + 向量落盘 + 增量更新）

Streamlit 是"给人看的"，这一层是"给程序调的"：三个业务接口 + 健康检查，
检索内核仍然复用 `rag_core`（切块、余弦、拒答语义一字不差），新增的是**持久化、增量、解析**。

```mermaid
flowchart LR
    C[客户端 / curl / 前端] -->|HTTP + SSE| A[FastAPI<br/>api/main.py]
    A --> R[Runtime<br/>编码器 + 内存索引]
    R --> S[VectorStore<br/>Chroma 落盘]
    A --> G[registry.py<br/>SQLite：文档表 + 历史表]
    A --> L[DeepSeek<br/>流式生成]
    K[knowledge_base/] -->|启动时增量同步| S
    U[上传 txt/md/pdf] -->|/upload| S
```

**本地启动**

```bash
pip install -r requirements.txt -r requirements-api.txt   # 后端多的依赖单独一份
uvicorn api.main:app --port 8000
# 首次启动会把 knowledge_base/ 里的文档增量同步进 data/chroma，然后才对外提供服务
# 打开 http://127.0.0.1:8000/docs 有自动生成的交互文档
```

**Docker 一把起**

```bash
docker compose up --build      # 冷构建约 12 分钟（见下方实测拆解）；只改代码重建 6–21 秒
curl http://127.0.0.1:8000/health
```

**构建耗时实测（2026-12-09，Windows 11 + Docker Desktop 29.10.1）**

| 场景 | 耗时 | 说明 |
|---|---|---|
| 冷构建（官方源） | **31 分钟** | torch 209MB 从 `download.pytorch.org` 下，实测 435 KB/s 且反复 `SSL: UNEXPECTED_EOF` |
| 冷构建（换源后） | **11.5 分钟** | 依赖层 158s + 模型预热 420s + 导出 108s |
| 只改代码重建 | **6–21 秒** | 依赖层与模型层命中缓存（Dockerfile 里依赖在前、代码在后） |
| 容器启动 → `/health` 200 | **12 秒** | 设了 `HF_HUB_OFFLINE=1`，不再联网校验模型 |

冷构建剩下的 420 秒几乎全在**预下载 95MB 向量模型**（`hf-mirror.com` 在容器里只有 ~230 KB/s，还会断流重试）。
这是"3 分钟能问答"的取舍：如果不预热，这 420 秒会挪到第一次请求上，用户第一次提问要等 7 分钟。

三个 build-arg 可覆盖（也可写进 `.env`）：

```bash
docker compose build \
  --build-arg TORCH_INDEX_URL=https://mirror.sjtu.edu.cn/pytorch-wheels/cpu \
  --build-arg PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple
```

| 参数 | 默认 | 国内推荐 | 依据（容器内实测） |
|---|---|---|---|
| `BASE_IMAGE` | `python:3.12-slim` | 镜像站地址（如 `docker.m.daocloud.io/library/python:3.12-slim`） | Docker Hub 鉴权偶发 `Bad Gateway` |
| `TORCH_INDEX_URL` | 官方 CPU 源 | 交大镜像 | 官方 435 KB/s ↔ 交大 **21 MB/s**（209MB 从 20 分钟降到 10 秒） |
| `PIP_INDEX_URL` | 官方 PyPI | 腾讯云镜像 | 容器内实测：官方 0.10 MB/s、阿里 0.08、清华 1.15、腾讯 **19.9 MB/s** |

> 注意：`PIP_INDEX_URL` 只在**构建期**生效，不会传进容器运行时；`HF_HUB_OFFLINE=1` 才是运行期的开关。

**接口一览**

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/upload` | multipart 上传 `.txt/.md/.pdf`；返回 `action=created/updated/unchanged` 与片段数 |
| POST | `/ask` | 提问，`text/event-stream` 流式返回；先发引用 `hits`（含 `strategy`/`reranked`），再发 `token`，最后 `done`；请求体可传 `strategy=vector\|hybrid` |
| GET | `/history?session_id=xxx` | 该会话的问答历史（问题、答案、引用、耗时） |
| GET | `/documents` | 已入库文档列表（doc_id / 片段数 / 指纹 / 更新时间） |
| DELETE | `/documents/{source}` | 按文件名删除，返回删掉的片段数 |
| GET | `/health` | `{status, chunks, model, collection, version}`，给 Docker healthcheck 用 |
| GET | `/metrics` | QPS、p50/p95/p99、拒答率、按策略分布；`?format=prometheus` 出文本格式 |

```bash
# 上传：同一份文件再传一次会返回 unchanged，不会重复编码
curl -F "file=@knowledge_base/常见问题.txt" http://127.0.0.1:8000/upload
# {"doc_id":"1f3c...","source":"常见问题.txt","chunks":12,"action":"created","fingerprint":"9eb6ab34e56a"}

# 提问（SSE）：-N 关掉缓冲，才能看到逐字输出
curl -N -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"电池能用多久","session_id":"demo","top_k":5}'
# event: hits     ← 引用来源（编号与答案里的 [1][2] 对应）
# event: token    ← 增量文本，可能很多条
# event: done     ← {refused, elapsed_ms}
```

**性能与并发（2026-12-09 实测，`bench_api.py`）**

压测口径：`/ask` 问一个知识库里没有的问题（只走检索 + 拒答，不调大模型），
**测之前先确认 `/health` 的 `chunks` 是 78**（这条别省，原因见下面"一次测量事故"）。
Windows 11 + Docker Desktop（12 核 / 7.6GB 给容器），c=8、32 个请求。

| 配置 | c=8 吞吐 | p95 | 压测时 `/health` p95（空载 5ms） |
|---|---|---|---|
| 初始：宿主目录挂载 + 同步检索 | 24 RPS | ~900ms | **155ms（34×）** |
| ① 检索与入库挪进线程池 | 24 RPS | ~900ms | 15ms（3.1×） |
| ② 数据卷改命名卷（当前默认） | **41 RPS** | **188ms** | 8ms（1.6×） |
| 对照：继续用宿主目录挂载 | 27 RPS | 443ms | — |
| 对照：`OMP_NUM_THREADS=1` vs `12` | 38–43 RPS | 无显著差异 | — |

三条结论，都是先测再改的：

1. **最大问题是事件循环被堵**，不是 CPU 不够。`async def` 里直接调同步检索，
   一个请求编码时所有人都卡住（`/health` p95 从 5ms 涨到 155ms）。挪进 `asyncio.to_thread` 后恢复正常。
2. **Windows 上别用宿主目录 bind mount 放 SQLite**。每次 fsync 走 9p/gRPC-FUSE：
   吞吐 27 → 41 RPS、p95 443 → 188ms。换成命名卷即可（`docker-compose.yml` 已默认）。
3. **线程数不是性能开关**。单请求只编码一条短 query，`OMP_NUM_THREADS=1` 和 `12` 实测没有差异；
   保留单线程只是为了并发时不出现"12 线程 × N 请求"的抢核，写进配置时可以，但别当成提速来源。

另外试过 `--workers 2`：内存从 415MB 翻到 864MB；吞吐那一次是在**空索引**上测的（见下面事故），
不能作为"没有收益"的证据——所以这条只保留内存结论，吞吐结论待重测。

> **一次测量事故（留个教训）**
> 我第一版压测给出的"容器本地盘 69 RPS、比默认线程快 3 倍"是假的。
> 原因：`docker run -e DATA_DIR=/tmp/data` 在 Git Bash 里被 MSYS 把 `/tmp/data` 改写成了
> `D:/dsh-tools/tmp/data`，容器里的知识库路径也是空路径 → 索引 0 个片段 →
> `rag.search` 直接短路返回，**测到的是"空转"的 QPS**。
> 纠正方式：压测脚本与流程里固定先断言 `/health.chunks == 78`，并在 README 里保留这条记录。

**鉴权、限流与可观测（第四阶段）**

三条都做最小可用，不做大而全：

| 能力 | 实现 | 边界 |
|---|---|---|
| 鉴权 | `X-API-Key` 头，`API_KEYS` 逗号分隔 | 留空 = 不鉴权（本地/演示默认），启动日志会 warning |
| 限流 | 每 Key × 每路径一个令牌桶（`RATE_LIMIT_RPS` / `RATE_LIMIT_BURST`） | 超限 429 + `Retry-After`；只限 `/ask`、`/upload` |
| 指标 | `/metrics`（JSON，或 `?format=prometheus`） | 5 分钟滑动窗口，最多留 5000 个样本；顶层分位数**只统计 `/ask`**，其它路径的 p95 在 `by_path` 里 |
| 日志 | 每次问答一行 JSON（`rag.ask`） | 带 `request_id`，与 SSE 的 `hits/done` 事件对得上 |

```bash
API_KEYS=demo-key RATE_LIMIT_RPS=5 RATE_LIMIT_BURST=10 uvicorn api.main:app --port 8000

curl -X POST localhost:8000/ask -H "X-API-Key: demo-key" -H "Content-Type: application/json" \
  -d '{"question":"电池能用多久"}'
curl localhost:8000/metrics | jq '.ask, .latency_ms'
```

一行日志长这样，可以直接被 Loki/ES 收走：

```json
{"event":"ask","request_id":"dd3228bc","session":"default","strategy":"vector",
 "rewritten":false,"refused":true,"hits":0,"elapsed_ms":1,"question":"今天天气怎么样"}
```

**看 `/metrics` 时注意口径**：`/ask` 是 SSE 流式接口，中间件记的耗时是"响应头返回"的时间（首字节），
不是整段答案生成完的时间。整段耗时看日志里的 `elapsed_ms`（服务端从检索到最后一个 token）。

两个刻意的取舍：

- **`/health` 与 `/metrics` 不鉴权**。探针和监控被 401 拦掉，比多暴露几个数字更糟；
  真要收紧就放到内网或反代后面，这一点写在代码注释里，别当成疏漏。
- **限流是进程内的**。单 worker 时准确；开多进程/多副本时每个进程各算一份，
  总配额会放大。要精确得放到网关或 Redis，这是我知道但没做的部分。

**提速：哪 100 倍能拿到，哪一段物理上拿不到**

先看时间到底花在哪（实测，单次 `/ask`，78 片段索引）：

| 环节 | 耗时 | 占比 | 能不能优化 |
|---|---|---|---|
| 查询向量编码（bge-small / CPU） | **17.8ms** | ~1% | 同句重复可缓存 → <0.1ms |
| 78×512 点积 | 0.062ms | ~0 | 已无优化空间 |
| 追问改写（一次小模型调用） | 0.4–1.0s | 0–50% | **自足问题直接跳过** |
| 大模型生成 | 1.3–2.1s | 70–95% | 不能：网络 + 模型解码 |

结论很直接：**端到端不可能 100 倍**，因为 70% 以上的时间在等 DeepSeek。
能把 100 倍拿到的只有一种情况——**同一个问题再问一次**（缓存回放）。

为此做了三件事，都不改变任何答案内容：

| 改动 | 作用 | 实测 |
|---|---|---|
| 查询向量缓存 `CachedEncoder`（LRU 512） | 同句省掉一次 17.8ms 编码 | 命中后编码 <0.1ms |
| **整段回答缓存** `AnswerCache` | 同问题 + 同策略 + 同知识库版本 → 直接回放 | **2.10s → 0.014s（约 150×）** |
| 改写判定 `needs_rewrite` | 只有含指代词或 ≤4 字的追问才改写 | 自足问题每次省 0.4–1.0s |

命中与不命中的真实数字（同一台机器、同一个容器）：

| 场景 | 优化前 | 优化后 | 倍数 |
|---|---|---|---|
| 同一问题第二次 | 2.10s | **0.014s** | ~150× |
| 拒答类问题第二次 | 47ms | **12ms** | ~4× |
| 带会话的自足问题 | 每次多付 0.4–1.0s 改写 | 0（跳过改写） | 单次省 0.4–1.0s |
| 全新问题 | 1.3–2.1s | 1.3–2.1s | **1×（诚实说）** |
| 同一句追问第二次 | 2.06s | 2.06s | 1×（未命中，见下） |

失效与边界（这些必须能说清，否则缓存就是"会骗人"）：

- 答案缓存的键 = 改写后的问题 + 策略 + top_k + 阈值 + **知识库版本**（片段数 + 登记表最后更新时间），
  上传/删除文档后版本变化，旧答案立刻失效（有测试 `test_upload_invalidates_cache`）；
- 换策略、换 `top_k`、换阈值都不共用缓存（防止"改了配置还看到老答案"）；
- **同一句追问第二次常常不命中**：改写结果依赖上下文，历史变了改写就可能不同，
  键自然不同。这是有意的保守——宁可不命中，也不要拿旧上下文里的答案回放；
- 缓存是**进程内**的，多副本各存一份；重启即清空（不做持久化，避免脏答案跨版本存活）；
- `/metrics` 的 `ask.served_from_cache` 与 `embed_cache.hit_rate` 就是用来避免"以为快了、其实只是缓存命中"的自欺。

**四个设计取舍（这段是最容易被追问的）**

1. **为什么选 Chroma 而不是 FAISS**：Chroma 在 Windows 上有 `cp39-abi3` 预编译 wheel，
   装 17 秒、不用 C++ 构建工具，且自带持久化 + 元数据过滤；代价是它把 `onnxruntime`
   一起装进来（约 200MB，而我们只用它存向量）。数据量到万级再考虑换 FAISS。
2. **距离不是相似度，但主链路里根本没有"距离"**：现在的检索是"把 Chroma 里的向量读回内存、
   用 numpy 算余弦"（为了不改 `rag_core` 的语义），全程没有 Chroma 的 distance，
   所以 0.40 天然就是相似度阈值。只有当你想让 Chroma 自己算近邻（`VectorStore.query()`）
   时，返回的才是 `距离 = 1 − 余弦`，那里做了换算；
   `test_chroma_query_converts_distance_to_similarity` 与
   `test_ann_query_agrees_with_numpy_ranking` 保证"ANN 与暴力检索的分数、排序一致"。
3. **增量更新的三层键**：文件指纹（内容 `sha1`）决定"要不要干活"；文档登记表决定
   "删哪些旧片段"；片段 id `{source}#{index}` 保证还能溯源到第几段。
   这里特意用**内容哈希**而不是 mtime——上传会把字节重写一遍，mtime 每次都变，用它做指纹就永远判不出 unchanged。
4. **镜像里预下载模型 + CPU 版 torch**：不预热的话第一个请求要现场下 95MB，
   "3 分钟能问答"就成空话；而默认从 PyPI 装 torch 会拖进一整套 CUDA 包（+2GB），
   所以 Dockerfile 先装 `--index-url .../whl/cpu` 的 torch。


---

## 🔁 检索策略与回归（第三阶段）

前两阶段做的是"能跑、能被集成"，这一阶段解决两件事：**策略可切换** 与 **改动有护栏**。

### 1）三种策略，默认只用最稳的那个

| 策略 | hit@1 | hit@3 | hit@5 | MRR | 说明 |
|---|---|---|---|---|---|
| `vector`（默认） | **82.5%** | **95.0%** | **100%** | **0.890** | 纯余弦，最快，50 条里没有一条漏出 top-5 |
| `hybrid` | 80.0% | 87.5% | 97.5% | 0.859 | 向量 + BM25 + RRF；**在本语料上略降** |
| `vector+rerank` | 100% | 100% | 100% | — | 每题多花约 950 token（50 题共 4.7 万），默认关 |

结论很反直觉但必须照着数据说：**混合检索在这个语料上是减分的**。
原因是 78 个片段、4 份文档、问题几乎都是"文档里原句改写"，BM25 那一路只会把
同义词近似、字面更接近的片段挤进来，把原本对的第一名挤掉。

所以"转正"不等于"默认开启"：hybrid 现在是**正式可选策略**（API 参数 / 网页端下拉 / 配置项），
有单测（`tests/test_retrieval.py`）和回归基线，但默认仍是 `vector`。
等语料里出现大量型号、报错码、缩写时，再按回归数据决定是否切换。

```bash
# 服务端默认策略
RETRIEVAL_STRATEGY=hybrid uvicorn api.main:app --port 8000
# 单次请求覆盖
curl -N -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
  -d '{"question":"IPX7 能泡水吗","strategy":"hybrid"}'
# rerank（花钱，默认关；按 query 缓存，重复问题不再计费）
RERANK_ENABLED=1 uvicorn api.main:app --port 8000
```

### 2）50 条固定回归：改代码前先有一条"拦得住"的线

```bash
python eval_regression.py                    # 跑 vector+hybrid 并与基线比对（约 20 秒）
python eval_regression.py --update-baseline  # 确认变好后更新基线
python eval_regression.py --selftest         # 不联网自检（CI 每次都跑）
```

- 基线文件：`eval_results/baseline.json`（每次评测另存带日期的完整报告）；
- 判定：hit@1/@3/@5 容差 2.5pp（50 条里错 1 条）、MRR 容差 0.02、拒答数容差 1 条；
  超出就 **exit 1**，可以直接挂到提交前检查或 CI 上；
- 还会打印"哪几条从命中变成未命中"，定位退化比看总分有用；
- CI 只跑 `--selftest`（假编码器，不下载模型），真实的 50 条评测留在本地跑——
  跑它需要 95MB 向量模型，这条边界要提前说清楚，免得被问"CI 为什么不跑真评测"。

### 3）这一阶段顺手修的一个真 bug

`hybrid_retrieval.py` 原来用 `id(chunk)` 做片段身份键。它只在"同一个对象"下成立：
索引一旦重建（上传文档、改知识库），片段对象会换新，旧 BM25 索引里的 id 全部对不上，
结果是**静默丢召回**——不报错，只是答案变差。现在改用 `(文件名, 片段序号)` 做键，
并加了 `test_bm25_is_rebuilt_when_index_changes` 盯着它。


---

## 📝 版本演进

| 版本 | 做法 | 为什么改 |
|---|---|---|
| **V1** | 把 `product_manual.txt` 全文塞进 Prompt | 先把链路跑通，但文档一长就爆上下文，还容易"注意力涣散" |
| **V2** | 多文档 + 向量检索 + top-k 召回（`rag_folder.py`） | 只把最相关的几段交给模型，省 token、更准 |
| **V3** | 网页版升级为多文档，加缓存、相对路径、国内镜像 | 让两端能力对齐，解决"换机器跑不了""每次交互重载模型" |
| **V4** | 换中文模型 + 结构优先切块 + 评测脚本 + 引用溯源 + 拒答阈值 | 从"能跑"到"可量化、可信任"（本文档的参数表就是这一步的产出） |
| **V5（进行中）** | 50 条评测 + BM25/RRF 实验 + LLM rerank/可答性判断 | 扩负样本后发现阈值拒答不够；详见 [`V5_PROGRESS.md`](V5_PROGRESS.md)，默认链路仍是 V4 |
| **V5.1（2026-12-07）** | 修 8 处边界 bug（空库崩溃、静默回退、缓存指纹、hybrid 误拒、`bool("false")` 等）+ 31 个单测 + CI + 依赖锁定 | 从"能演示"到"敢被追问"：默认链路不变，但每个 bug 都有回归测试；详见 [`docs/改造说明-2026-12-07.md`](docs/改造说明-2026-12-07.md) |
| **V6.3（2026-12-09）** | 鉴权（X-API-Key）+ 令牌桶限流 + `/metrics` + 结构化日志 | 从"能集成"到"能对外开放"：知道谁在调、调多快、花了多少；并纠正了一处压测口径错误 |
| **V6.2（2026-12-09）** | 并发三处修复（检索出事件循环 / torch 单线程 / 命名卷）+ 多轮记忆 | 并发压测把 c=8 从 24 RPS、p95 904ms 提到 41 RPS、p95 165ms；追问"那它呢"不再失效 |
| **V6.1（2026-12-09）** | 检索策略层 `retrieval.py`（vector/hybrid/rerank 统一入口）+ 50 条固定回归基线（`eval_regression.py`，超容差 exit 1）+ 修 BM25 的 `id()` 身份键 bug | 从"能集成"到"改得放心"：策略可选但不乱开，任何改动先过 50 条回归 |
| **V6（2026-12-08）** | 新增 `api/`：FastAPI 三个接口 + SSE + Chroma 落盘 + 内容哈希增量 + PDF 解析 + Docker 一键起；测试 31 → 46 | 从"能演示"到"能被集成"：检索内核没动，外面套了一层可被程序调用的接口，并解决了"重启就丢索引" |

---

## 🧪 V5 实验记录（进行中，2026-11-07）

> 默认链路**仍是 V4**；下面是实验数据，不是已上线版本。完整过程见 [`V5_PROGRESS.md`](V5_PROGRESS.md)。

| 方案 | hit@1 | hit@3 | hit@5 | MRR@5 | 负样本拒答 | 正样本误拒 |
|---|---|---|---|---|---|---|
| V4 纯向量（baseline） | 82.5% | 95.0% | 100% | 0.890 | 3/10 | 0/40 |
| + BM25/RRF（权重 0.3） | 80.0% | 87.5% | 97.5% | 0.859 | 3/10 | 0/40 |
| + LLM rerank | **100%** | **100%** | **100%** | **1.000** | **10/10** | 0/40 |

> 三行数字都能用 `eval_results/*.json` 复现（2026-12-07 重跑校验过，baseline 与 rerank 完全一致）。
> BM25/RRF 的问题不是"拒答变差"，而是**排序掉点**：hit@5 从 100% 掉到 97.5%（少命中 1 条），
> 说明在这个 78 片段的小语料上，关键词通道会把"电池""刷头"这类高频词当强信号。

**结论**：
- 扩到 40 正 + 10 负后，0.40 阈值只拦下 3/10 负样本——**单一分数阈值不够**；
- BM25 在这个 78 片段的小语料上反而掉点，**不默认开启**；
- LLM rerank 指标最好，但约 950 token/次、延迟更高，且 40+10 规模仍小，
  只能作为**可选实验**，不能对外说“准确率 100%”。

---

## ⚠️ 已知限制

1. **没有默认启用的 cross-encoder rerank**：top-k 直接按向量相似度排序后进 Prompt。
   V5 里做了可选的 LLM rerank 实验（`llm_rerank.py`），但成本/延迟高、默认关闭；
   `bge-reranker-base` 的下载本次卡在 0 字节，还没跑成。
2. **默认纯向量，没有关键词兜底**：`IPX7`、`SmartPulse` 这类专有名词理论上 BM25 会更稳。
   V5 做了可选的 `hybrid_retrieval.py`（BM25 + RRF），但在当前 78 片段语料上掉点，默认关闭；
   等语料变大、专有名词变多再验证。
3. **评测集偏小**：V4 基线是 15 条问题 + 4 条负样本；V5 实验扩到 40 正 + 10 负，
   仍然不足以支撑"准确率"级别的结论。
4. **多轮记忆靠"改写"而不是完整对话状态机**：默认参考最近 2 轮，把追问改写成独立问题；
   不做槽位继承、不做指代消解模型，跨会话不共享上下文。三个副本各自读同一个 SQLite，
   所以历史是共享的、改写却是无状态的——这是有意的简化，别当成"完整多轮对话"。HTTP 接口里的
   `/history` 只是把问答存下来可查，并不参与改写问题。
5. **只支持 .txt / .md / .pdf**：Word、网页、表格还没接。扫描版 PDF（没有文本层）
   会明确报错"需要 OCR"，不会把空文档静默入库。
6. **索引不落盘（Streamlit 版）**：网页版每次启动重新编码（78 个片段约 1 秒）。
   后端已经落盘（Chroma），两个入口的取舍不同：演示要"零配置"，后端要"重启不丢"。
7. **切块没有真正的"硬上限"**：200 字是目标值，一整句超过 200 字时会整句保留
   （当前 78 段里有 7 段超过 200 字，最长 249 字），因为按字数硬切会把题干和答案切开。
   要改成严格上限，需要先确认检索指标不下降。
8. **后端没有鉴权与限流**：`/upload`、`/ask` 谁都能调，只做了扩展名白名单与 10MB 上限。
   API Key 鉴权、限流、多用户隔离是第四阶段的事（放在招聘会之后做，避免改崩主链路）。
9. **单进程 + 内存索引**：`/upload` 之后会把整份向量从 Chroma 读回内存（78 片段是毫秒级），
   多实例部署时各自的索引不会自动同步——真要多副本，得让检索直接查 Chroma 而不是内存矩阵。
10. **Chroma 依赖偏重**：它连带装 `onnxruntime` + `opentelemetry`（约 200MB），
    而我们只用它存向量。数据量到万级、或镜像大小成为问题时，再评估换 FAISS。

---

## 🧠 学习心得

这个项目最大的收获不是"跑通了 RAG"，而是**学会了用评测代替感觉**。

一开始我以为检索效果不好是因为切块没切好，于是反复调切块参数——直到我写了 15 条问题的评测集才发现：
真正的问题是英文 embedding 对中文没有区分度（无关问题的相似度 0.75，比相关问题的 0.58 还高），
切块再怎么调都救不回来。**没有评测的时候，我连自己改的是好是坏都不知道。**

现在这个仓库里保留了两样东西：`eval_retrieval.py` 这个"尺子"，和 README 里那张参数对比表。
下次换模型、换切块策略，跑一遍就知道是涨还是跌。

---

## 👤 作者

Meatball Potatoes
