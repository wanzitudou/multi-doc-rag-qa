# 变更记录

格式参考 [Keep a Changelog](https://keepachangelog.com/)，版本号按语义化版本。
每个版本的"验证"一栏写的是**当时实际跑出来的结果**，不是计划。

## [0.4.0] - 2026-12-10

换库（4 篇产品文档 → 448 篇官方技术文档）后的收敛与瘦身。

### 变更
- **拒答阈值 0.43 → 0.60**：新库 20 条评测实测 Pmin 0.677 / Nmax 0.531，两类首次完全可分；
  0.43 下负例只有 2/8 拒答，0.60 下 8/8 拒答且正例零误拒。详见 ADR 0002 决策二。
- **知识库改为宿主挂载** `./knowledge_base:/app/knowledge_base:ro`：换文档重启即生效，不必重建镜像。
- **索引落盘缓存**：`build_index_from_folder` 编码一次后 mmap 载入，
  17198 片段冷启动 **612s → 1.53s**（约 400×）；缓存损坏/只读卷自动回退重算。
- **评测收敛为一套 20 条**：`eval_newbank.py`（12 正 + 8 负），带 `--selftest` 供 CI。

### 移除
- 旧库评测套件整体删除（**已随语料失效，跑起来即 `KeyError`**）：
  `eval_retrieval.py`、`eval_retrieval_v5.py`、`eval_regression.py`、`eval_refusal_roc.py`、
  `eval_bank.py`、`eval_answer.py`、`tests/test_bank.py`，以及 `eval_results/` 下 7 份旧基线产物。
- `product_manual.txt`（V1 遗留单文档）、`V5_PROGRESS.md`（已完成的进度记录）、
  `docs/第二阶段设计草案-2026-12-08.md`（已被 ADR 取代）。
- 代码量 7187 → 5687 行（-21%），测试 130 → 137 条全绿。

### 修复
- `tests/test_bank.py` 在真实环境（新语料）下报 `KeyError: '产品手册.txt'` —— 删除失效题库后消失。
- 清理 README 中重复出现两遍的"分层题库"整段、CHANGELOG 中重复的 5 行。

## [0.3.0] - 2026-12-10

面向"可被追问、可被集成、可被维护"的一次收敛。

### 新增
- **检索策略层** `retrieval.py`：vector / hybrid / 可选 rerank 的统一入口，拒答规则与策略解耦。
- **50 条固定回归** `eval_regression.py` + `eval_results/baseline.json`：容差命中即 exit 1。
- **34 条属性测试** `tests/properties/`：每条对应一个真实修过的 bug；变异验证确认它们真能抓住 bug。
- **不变量清单** `docs/不变量清单-2026-12-10.md`：31 条隐含假设，26 成立 / 3 反例（已修）/ 2 条件成立。
- **多轮记忆**：追问改写成独立问题再检索；只在含指代词或 ≤4 字时触发。
- **两层缓存**：查询向量缓存 + 整段回答缓存（键含知识库版本与运行时配置）。
- **鉴权与限流**：`X-API-Key` + 每 Key×每路径令牌桶；`/metrics`（JSON / Prometheus）；结构化 JSON 日志。
- **工程底座**：`pyproject.toml`（ruff + 覆盖率门禁）、`Makefile`、pre-commit、5 份 ADR。
- **分层题库** `eval_bank.py`（141 条，8 种题型）+ **答案级评测** `eval_answer.py`（含失败归因）；
  标注自洽由 `tests/test_bank.py` 强制校验。首次基线：hit@1 76.1%、近邻负样本漏拒 17/20、
  答案事实覆盖 100%、引用有原文支撑 70.8%。

### 变更
- Docker 构建：冷构建 31 分钟 → **11.5 分钟**；改代码重建 6–21 秒；启动 29 秒 → **12 秒**。
- 并发：c=8 从 24 RPS / p95 900ms → **41 RPS / p95 188ms**；压测时 `/health` p95 155ms → **8ms**。
- 同题重复提问：2.10s → **0.014s**（回答缓存回放）。
- 拒答阈值 0.40 → **0.43**：用 ROC 量化后（`eval_refusal_roc.py`，AUC 0.88），
  在零误拒前提下把漏拒从 80% 降到 60%、准确率 84% → 88%；回归门禁新增 `pos_refused` 项。
- 镜像只 COPY 到必要文件；数据卷默认命名卷（Windows bind mount 吞吐损失约 40%）。

### 修复
- 空知识库 `hits[0]` 崩溃；模型加载失败**静默**退英文模型；缓存指纹不含切块参数。
- hybrid 用融合分数比阈值导致**误拒**；`bool("false") == True` 让"资料不足"被判可答。
- `id(chunk)` 当身份键 → 索引重建后**静默丢召回**。
- 镜像漏 COPY 新增模块 → 容器启动 `ModuleNotFoundError`。
- 登记表写失败留下孤儿片段（现回滚）；改切块参数不重切（现按参数重算）。
- 答案缓存键漏运行时配置 → 开 rerank 后仍回放旧答案。
- 指标 p95 被 1ms 的 `/health` 稀释成 1ms。

### 验证
- `pytest -q`：**124 passed**（85 例子 + 34 属性 + 5 不变量回归）；覆盖率 **87%**（门禁 80%）。
- `ruff check .`：**0 问题**。
- 50 条回归：vector 82.5 / 95 / 100（MRR 0.890），与基线一致，门禁通过。
- 容器：`compose up` → healthy 12 秒；真问答 232 帧 / 2.17 秒。

## [0.2.0] - 2026-12-08

- 新增 `api/`：`/upload`、`/ask`(SSE)、`/history`、`/documents`、`DELETE`、`/health`。
- Chroma 落盘 + SQLite 登记与历史；内容 sha1 增量；PDF 解析（扫描件显式拒绝）。
- Docker 一键起；测试 31 → 46。

## [0.1.0] - 2026-12-07

- 修 8 处正确性 bug 并补 31 个单测 + CI（3.11/3.12）+ 依赖分层。
- 上线 Streamlit Cloud（Python 3.14 无 numpy wheel 的坑记入 README）。
