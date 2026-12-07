"""让 tests/ 能直接 `import rag_core`：把仓库根目录加到 sys.path。

没有这一步的话，pytest 从 tests/ 目录收集用例时就找不到顶层模块。
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
