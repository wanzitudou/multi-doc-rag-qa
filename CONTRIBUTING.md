# 参与开发

## 环境

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-core.txt -r requirements-api.txt pytest hypothesis ruff pytest-cov
pip install pre-commit && pre-commit install        # 可选，但推荐
```

## 提交前必须过的三道门

```bash
make lint    # ruff check，零容忍
make cov     # pytest + 覆盖率 ≥ 80%
make eval    # 改过检索/切块/阈值才需要；50 条回归必须不超容差
```

## 约定

- **新增行为必须有测试**；修 bug 必须补一条能复现的回归测试（例子测试或属性测试都行）。
- **改了检索、切块、阈值、prompt** → 必须跑 `make eval` 并把新基线写进提交说明。
- **改架构决策**（默认策略、存储、并发、缓存语义）→ 在 `docs/adr/` 新增或更新一份 ADR，不要只写在 commit message 里。
- 提交信息用 `类型(范围): 一句结论`，正文写"为什么"和"验证结果"，不要写"优化了一下"。
- 不要在仓库里提交 `.env`、`data/`、`eval_results/regression_*.json`（已被 gitignore）。

## 目录约定

| 路径 | 作用 |
|---|---|
| `rag_core.py` | 检索内核（切块 / 编码 / 余弦 / 拒答 / Prompt），不依赖 FastAPI |
| `api/` | 服务层：路由、存储、登记表、缓存、鉴权、指标 |
| `retrieval.py` | 策略层：vector / hybrid / rerank 的统一入口 |
| `tests/` | 例子测试 + 属性测试；`tests/properties/` 是后者 |
| `eval_*.py` | 评测与回归；`bench_api.py` 压测 |
| `docs/adr/` | 架构决策记录（为什么这么做） |
