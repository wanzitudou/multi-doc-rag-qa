"""RAG 核心逻辑：切块 → 向量化 → 检索 → 生成。

被 app.py（网页版）和 rag_folder.py（命令行版）共用，本身不含任何 UI 代码，
所以可以被单独 import、单独测试。
"""

from __future__ import annotations

import glob
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

# 必须在 import sentence_transformers 之前设置，否则镜像不生效
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ---------------- 可调配置 ----------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-zh-v1.5")
FALLBACK_MODEL = "all-MiniLM-L6-v2"          # 中文模型下载失败时的兜底

KNOWLEDGE_DIR = os.getenv("KNOWLEDGE_DIR", "knowledge_base")
# 下面三个参数是在**旧库**（4 篇产品文档 / 78 片段）上比出来的，对比脚本 `eval_retrieval.py`
# 已随旧语料删除，结论保留在 README「参数是怎么定的」：
# 200/40/90 这组 hit@1 = 80%、hit@5 = 100%，优于 300/50 和 400/60 两组。换库后沿用同一组参数。
CHUNK_SIZE = 200                              # 切块的"目标"字数：整句优先，超长句宁可超也不拆句
CHUNK_OVERLAP = 40                            # 重叠窗口上限（实际 12~40 字，见 split_text 注释）
PACK_UNTIL = 90                               # 当前片段不足这么多字时才允许并入下一块
MIN_CHUNK_LEN = 30                            # 过短的片段直接丢弃
DEFAULT_TOP_K = 5
# 2026-12-10 换库（448 篇官方文档 / 17198 片段）后重新标定：
#   新库 20 条评测（12 正例 + 8 负例）实测 Pmin=0.677、Nmax=0.531，两类首次不再重叠。
#   取中间值 0.60：正例全部高于它（最低 0.677，余量 0.077），负例全部低于它（最高 0.531，余量 0.069）。
# 旧值 0.43 是按 4 文档小库（78 片段）扫出来的，换库后 8 条负例有 6 条漏拒——库越大，
# 随机片段撞上 0.43~0.5 的噪声概率越高，阈值必须随库重标，不能沿用。
# 样本仅 20 条，若后续评测集扩大应重跑 ROC 再定（见 ADR 0002）。
DEFAULT_MIN_SCORE = 0.60
# 索引缓存目录：编码结果只取决于「文件+切块参数+模型」，没理由每次启动重算。
# 448 篇 → 17198 片段，单线程编码 612s；缓存命中后 mmap 载入约 1.3~1.5s。
INDEX_CACHE_DIR = os.getenv("INDEX_CACHE_DIR", os.path.join("data", "index_cache"))

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
# 实测（2026-12-07）：同一句回答，deepseek-chat 是 57 token / ≈0.67s，
# deepseek-v4-flash 默认带思考过程（reasoning）→ 143 token / ≈1.05s。
# RAG 场景只需要"照资料摘要"，不需要思考链，所以默认用非思考版。
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
REQUEST_TIMEOUT = 30

# bge-zh v1.5 已经不需要给 query 加检索指令；实测加了反而让相关/无关的分数间隔变小。
# 如果换成 v1 版模型，可以用环境变量 QUERY_PREFIX 打开。
QUERY_PREFIX = os.getenv("QUERY_PREFIX", "")

# 实际加载成功的模型名。正常情况下等于 EMBED_MODEL；一旦回退，界面会显式提示，
# 免得"看着是中文模型、跑的其实是英文模型"。
ACTIVE_EMBED_MODEL = EMBED_MODEL

REFUSAL = "哎呀，我翻遍了手册也没找到这个问题的答案，要不您换个问法试试？"


# ---------------- 数据结构 ----------------
@dataclass(frozen=True)
class Chunk:
    """一个文本片段 + 它的出处，出处是引用溯源的基础。"""
    text: str
    source: str      # 文件名
    index: int       # 文件内第几段


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass
class Index:
    model: object
    chunks: list[Chunk]
    embeddings: object          # np.ndarray, shape (len(chunks), dim)


# ---------------- 1. 切块 ----------------
# 以序号、项目符号、Q1、小标题开头的行，都是一个"新条目"的起点
_ITEM_START = re.compile(r"^\s*(?:\d+[.、)）]|[•·\-*]\s|[Qq]\d+\s*[:：]|【|第[一二三四五六七八九十]+[章节条])")
_SENTENCE_END = re.compile(r"(?<=[。！？；!?;])")


def _blocks(text: str) -> list[str]:
    """先按"段落 / 列表项 / 表格行"把文本拆成结构块，尽量不破坏表格和编号列表。"""
    blocks: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            blocks.append("\n".join(buf))
            buf.clear()

    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            flush()
            continue
        if _ITEM_START.match(line):
            flush()
            buf.append(line)
        elif "\t" in line and buf and "\t" not in buf[-1]:
            # 表格行单独成块，避免把表格和正文粘在一起
            flush()
            buf.append(line)
        else:
            buf.append(line)
    flush()
    return blocks


def _split_long(block: str, size: int) -> list[str]:
    """超长块按中文句末标点切开，再合并到接近 size 为止。"""
    if len(block) <= size:
        return [block]
    parts: list[str] = []
    cur = ""
    for sent in _SENTENCE_END.split(block):
        if not sent:
            continue
        if len(cur) + len(sent) > size and cur:
            parts.append(cur)
            cur = sent
        else:
            cur += sent
    if cur:
        parts.append(cur)
    return parts


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP,
               pack_until: int = PACK_UNTIL) -> list[str]:
    """把一篇文档切成片段。

    策略是"结构优先、尺寸兜底"：先按段落/编号/表格行拿到结构块，只有当当前片段
    还不足 pack_until 字时才并入下一块 —— 这样 FAQ 的一条问答不会被塞进同一段，
    而短句又不会各自成段。

    关于`size`：它是**目标**而不是硬上限。`_split_long` 只在句子边界处切，
    所以"一整句就超过 size"时这一句会被完整保留（当前语料最长片段 249 字）。
    拆句能省字数，但会把题干和答案切开，检索效果反而更差，所以这里选择不拆。

    关于`overlap`：取上一段最后 `overlap` 字作为下一段的开头；如果这段尾部里含换行，
    只保留第一个换行之后的部分（避免下一段从半行开始）。所以实际重叠是 12~40 字不等，
    不是固定的 40 字——这一点写清楚，免得面试时被追问"重叠到底多少"。
    """
    pieces: list[str] = []
    for block in _blocks(text):
        pieces.extend(_split_long(block, size))

    chunks: list[str] = []
    cur = ""
    for piece in pieces:
        if not cur:
            cur = piece
        elif len(cur) < pack_until and len(cur) + len(piece) + 2 <= size:
            cur += "\n\n" + piece
        else:
            chunks.append(cur)
            # 用上一块尾部做重叠，避免答案正好被切在边界上
            tail = cur[-overlap:] if overlap > 0 else ""
            tail = tail[tail.find("\n") + 1:] if "\n" in tail else tail
            cur = (tail + "\n\n" + piece).strip() if tail else piece
    if cur:
        chunks.append(cur)

    return [c.strip() for c in chunks if len(c.strip()) >= MIN_CHUNK_LEN]


def load_chunks(folder: str = KNOWLEDGE_DIR,
                size: int = CHUNK_SIZE,
                overlap: int = CHUNK_OVERLAP,
                pack_until: int = PACK_UNTIL) -> list[Chunk]:
    """读取文件夹下所有 .txt，切块并保留出处。"""
    chunks: list[Chunk] = []
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            content = f.read()
        name = os.path.basename(path)
        for i, text in enumerate(split_text(content, size, overlap, pack_until)):
            chunks.append(Chunk(text=text, source=name, index=i))
    return chunks


def knowledge_fingerprint(folder: str = KNOWLEDGE_DIR) -> str:
    """给知识库拍个指纹：每个 .txt 的文件名 + 字节数 + 修改时间。

    用途是当缓存键：改了/加了/删了文档，指纹就会变，缓存自然失效并重建索引，
    不用重启 Streamlit。没用文件内容哈希是因为大文件每次全量读一遍太慢，
    "大小 + 修改时间"已经足够区分正常情况下的人工改动。
    """
    import hashlib

    parts: list[str] = []
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        st = os.stat(path)
        parts.append(f"{os.path.basename(path)}:{st.st_size}:{st.st_mtime_ns}")
    raw = "|".join(parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12] if raw else "empty"


# ---------------- 2. 向量化 ----------------
def load_model(name: str = EMBED_MODEL, strict: bool = False):
    """加载 embedding 模型。

    `strict=False`（网页版/命令行）：中文模型加载失败时回退英文模型，保证还能演示；
    `strict=True`（评测脚本）：直接抛错。因为英文模型跑出来的 hit@ 会掉到 30% 左右，
    静默回退会让人误以为"改了代码效果变差"，排查半天。
    """
    from sentence_transformers import SentenceTransformer

    global ACTIVE_EMBED_MODEL
    try:
        model = SentenceTransformer(name)
        ACTIVE_EMBED_MODEL = name
        return model
    except Exception as exc:                      # 网络/磁盘/模型不存在
        if strict:
            raise RuntimeError(
                f"向量模型 {name} 加载失败（{type(exc).__name__}）：评测已中止。"
                f"不会静默回退到 {FALLBACK_MODEL}，否则指标没有可比性。"
            ) from exc
        print(f"[warn] 加载 {name} 失败（{type(exc).__name__}），本次回退到 {FALLBACK_MODEL}：")
        print("[warn] 英文模型对中文几乎没有区分度，检索效果会明显变差；")
        print("[warn] 这只适合临时演示，不要用这个结果做评测或写进简历。")
        ACTIVE_EMBED_MODEL = FALLBACK_MODEL
        return SentenceTransformer(FALLBACK_MODEL)


def build_index(chunks: Sequence[Chunk], model) -> Index:
    """把片段编码成归一化向量。归一化后，点积就等于余弦相似度。"""
    embeddings = model.encode(
        [c.text for c in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
    )
    return Index(model=model, chunks=list(chunks), embeddings=embeddings)


def build_index_from_folder(model, folder: str = KNOWLEDGE_DIR,
                            size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP,
                            pack_until: int = PACK_UNTIL,
                            use_cache: bool = True) -> Index:
    """切块 + 编码，带**落盘缓存**。

    为什么需要：448 篇文档切成 17198 个片段，单线程编码要 612 秒（实测）。
    而这段结果只取决于「文件内容 + 切块参数 + 模型」，与进程无关——
    每次启动都重算一遍是纯浪费。

    缓存键 = 知识库指纹 + 三个切块参数 + 模型名，任何一项变化都自然失效。
    命中时用 mmap 载入 .npy（不整读进内存），17198×512 的矩阵实测 <0.1s。
    """
    chunks = load_chunks(folder, size, overlap, pack_until)
    if not use_cache or not chunks:
        return build_index(chunks, model)

    key = _index_cache_key(folder, size, overlap, pack_until)
    cache_dir = Path(INDEX_CACHE_DIR)
    emb_path = cache_dir / f"{key}.npy"
    chunk_path = cache_dir / f"{key}.json"

    cached = _load_cached_index(model, emb_path, chunk_path, len(chunks))
    if cached is not None:
        return cached

    index = build_index(chunks, model)
    _save_cached_index(index, cache_dir, key)
    return index


def _index_cache_key(folder: str, size: int, overlap: int, pack_until: int) -> str:
    import hashlib

    raw = f"{knowledge_fingerprint(folder)}|{size}|{overlap}|{pack_until}|{EMBED_MODEL}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _load_cached_index(model, emb_path: Path, chunk_path: Path, expect: int) -> Index | None:
    """缓存坏了就当没有：读失败、形状不符、片段数不符，一律安静回退到重算。"""
    import json

    import numpy as np

    if not (emb_path.exists() and chunk_path.exists()):
        return None
    try:
        embeddings = np.load(emb_path, mmap_mode="r")
        meta = json.loads(chunk_path.read_text(encoding="utf-8"))
        if len(meta) != expect or embeddings.shape[0] != expect:
            return None
        chunks = [Chunk(text=m["text"], source=m["source"], index=int(m["index"])) for m in meta]
        return Index(model=model, chunks=chunks, embeddings=embeddings)
    except Exception:                                  # 损坏/半写入/编码不符
        return None


def _save_cached_index(index: Index, cache_dir: Path, key: str) -> None:
    """先写临时文件再原子替换，避免并发进程读到写了一半的缓存。"""
    import json
    import tempfile

    import numpy as np

    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".npy", delete=False) as fh:
            np.save(fh, np.asarray(index.embeddings, dtype=np.float32))
            tmp_emb = Path(fh.name)
        meta = [{"text": c.text, "source": c.source, "index": c.index} for c in index.chunks]
        tmp_meta = cache_dir / f".{key}.json.tmp"
        tmp_meta.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        tmp_emb.replace(cache_dir / f"{key}.npy")
        tmp_meta.replace(cache_dir / f"{key}.json")
    except Exception:                                  # 只读目录/磁盘满：缓存是优化，不该让主流程失败
        pass


# ---------------- 3. 检索 ----------------
def search(question: str, index: Index, top_k: int = DEFAULT_TOP_K,
           min_score: float = 0.0) -> tuple[list[Hit], bool]:
    """返回 (命中的片段, 是否应当拒答)。

    拒答条件是"最高分低于 min_score"，这样既能省下 API 调用，也能压住幻觉。
    知识库为空时直接返回 ([], True)：调用方不必再判空，也就不会出现 hits[0] 崩掉。
    """
    import numpy as np

    if not index.chunks:
        return [], True

    q = index.model.encode(
        [QUERY_PREFIX + question],
        normalize_embeddings=True,
        show_progress_bar=False,
    )[0]
    scores = np.asarray(index.embeddings) @ q
    order = np.argsort(scores)[::-1][:top_k]
    hits = [Hit(chunk=index.chunks[i], score=float(scores[i])) for i in order]
    refused = bool(min_score > 0 and (not hits or hits[0].score < min_score))
    return hits, refused


# ---------------- 4. 生成 ----------------
def build_prompt(question: str, hits: Iterable[Hit]) -> str:
    context = "\n\n".join(
        f"[{i}] 来源：{h.chunk.source}\n{h.chunk.text}"
        for i, h in enumerate(hits, start=1)
    )
    return f"""你是一个幽默风趣的产品推荐官，用轻松活泼的口吻回答，但事实必须来自参考资料。

要求：
1. 只依据【参考资料】作答，不要编造资料里没有的参数、价格、承诺。
2. 参考资料里确实没有答案时，就认为资料中未找到，不要猜测。
3. 用到的每条信息后面标注来源编号，例如 [1][2]。

【参考资料】
{context}

【用户问题】
{question}

回答："""


def generate(question: str, hits: Sequence[Hit], api_key: str | None) -> str:
    """调用 DeepSeek 生成最终回答。任何异常都以可读文本返回，不抛出。"""
    import requests

    if not api_key:
        return "未配置 API Key：请在 .env 里设置 DEEPSEEK_API_KEY。"
    if not hits:
        return REFUSAL

    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [{"role": "user", "content": build_prompt(question, hits)}],
        "temperature": 0.3,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        resp = requests.post(DEEPSEEK_URL, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
    except Exception as exc:
        return f"请求异常：{type(exc).__name__}: {exc}"

    if resp.status_code != 200:
        return f"API 请求失败（{resp.status_code}）：{resp.text[:200]}"
    try:
        return resp.json()["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, ValueError):
        return f"返回格式异常：{resp.text[:200]}"


def api_key_from_env() -> str | None:
    """命令行版用：从环境变量（或 .env）读取 Key。"""
    from dotenv import load_dotenv

    load_dotenv()
    return os.getenv("DEEPSEEK_API_KEY")
