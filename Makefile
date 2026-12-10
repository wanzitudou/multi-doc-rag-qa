# 常用操作集中在这里：新同学只需要记住 `make help`。
# Windows 若没有 make，直接照抄每条命令的 `run` 部分即可（命令本身就是文档）。

PY ?= python
RUFF ?= $(PY) -m ruff
PYTEST ?= $(PY) -m pytest

help:
	@echo "install   安装依赖（core + api + 测试工具）"
	@echo "lint      静态检查（ruff，零容忍）"
	@echo "fix       自动修复能修的 lint 问题"
	@echo "test      单元测试 + 属性测试"
	@echo "cov       测试 + 覆盖率门禁（低于 80% 失败）"
	@echo "eval      50 条固定回归（需向量模型，约 20 秒）"
	@echo "bench     并发压测（需先在 8000 端口起服务）"
	@echo "smoke     容器冒烟（health + 一次拒答问答 + metrics）"
	@echo "ci        等价于 lint + cov（提交前跑这个）"

install:
	$(PY) -m pip install -r requirements-core.txt -r requirements-api.txt pytest hypothesis ruff pytest-cov

lint:
	$(RUFF) check .

fix:
	$(RUFF) check . --fix

test:
	$(PYTEST) -q

cov:
	$(PYTEST) -q --cov --cov-report=term-missing --cov-fail-under=80

eval:
	$(PY) eval_regression.py

bench:
	$(PY) bench_api.py --mode interference --concurrency 4 --requests 24

smoke:
	curl -s localhost:8000/health
	curl -s -o /dev/null -w "ask:%{http_code} %{time_total}s\n" -X POST localhost:8000/ask \
		-H "Content-Type: application/json" -d '{"question":"今天天气怎么样"}'
	curl -s localhost:8000/metrics | $(PY) -c "import json,sys; d=json.load(sys.stdin); print('p95(ms)=', d['latency_ms']['p95'], 'refusal=', d['ask']['refusal_rate'])"

ci: lint cov
