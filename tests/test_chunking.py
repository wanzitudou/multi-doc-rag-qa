"""切块逻辑的单元测试。

这里不下载向量模型、不调 API，纯字符串处理，跑一次不到 1 秒，
所以可以放在 CI 里每次 push 都跑。
"""

import rag_core as rag


def test_item_start_starts_new_chunk():
    """编号列表的每一项都是新片段：避免"第 1 条"的答案跑到"第 2 条"里。"""
    text = (
        "1. 电池续航 45 天，按每天使用两次、每次两分钟的标准模式计算，实测偏差不超过三天。\n"
        "2. 充满电大约需要 4.5 小时，支持过充保护，整夜插电也没有安全问题。\n"
        "3. 防水等级 IPX7，可以在一米深的水中浸泡三十分钟，冲洗机身时不用拆刷头。"
    )
    chunks = rag.split_text(text, size=200, overlap=0, pack_until=0)
    assert len(chunks) == 3
    assert chunks[0].startswith("1.")
    assert all(c.startswith(tuple("123")) for c in chunks)


def test_short_blocks_are_packed():
    """短块会先合并：否则一句一行会让片段碎成渣，向量也表达不出完整语义。"""
    text = (
        "电池续航 45 天，按每天使用两次、每次两分钟的标准模式计算，实测偏差不超过三天。\n\n"
        "充电时间 4.5 小时，支持过充保护，整夜插电也没有安全风险，出差前充一次就够用。"
    )
    merged = rag.split_text(text, size=200, overlap=0, pack_until=90)
    split = rag.split_text(text, size=200, overlap=0, pack_until=0)
    assert len(merged) == 1
    assert len(split) == 2
    assert len(merged[0]) > len(split[0])


def test_size_is_target_not_hard_cap():
    """size 是"目标值"不是硬上限：一整句超长时整句保留，不按字数硬切。

    README 以前写"硬上限 200 字"是错的（实测有 249 字的片段）。
    这个用例把真实行为固定下来：宁可超字数，也不把一句话拦腰截断。
    """
    long_sentence = "这是一句非常长的话" * 30 + "。"
    chunks = rag.split_text(long_sentence, size=200, overlap=0, pack_until=0)
    assert len(chunks) == 1
    assert len(chunks[0]) > 200
    assert chunks[0].endswith("。")


def test_overlap_is_kept_between_chunks():
    """相邻片段要有重叠，且重叠内容确实来自上一段的尾部。

    注意实际重叠是 12~40 字而非固定 40 字：尾部含换行时会裁到第一个换行之后。
    """
    block_a = "第一部分内容" * 20
    block_b = "第二部分内容" * 20
    chunks = rag.split_text(f"{block_a}。\n{block_b}。", size=100, overlap=30, pack_until=0)
    assert len(chunks) >= 2
    # 后一段的开头应当取自前一段的尾部（允许被裁到整行起点）
    head = chunks[1][:10]
    assert head in chunks[0]
    assert len(head) <= 30


def test_tiny_piece_is_dropped():
    """太短的碎片（默认 < 30 字）直接丢弃，避免污染检索结果。"""
    chunks = rag.split_text("正常的一段话，长度足够构成一个片段。" * 2 + "\n\n好的", size=200,
                            overlap=0, pack_until=0)
    assert chunks
    assert all(len(c) >= rag.MIN_CHUNK_LEN for c in chunks)
    assert not any(c == "好的" for c in chunks)


def test_load_chunks_keeps_source_and_index(tmp_path):
    """load_chunks 要给每个片段记下"出自哪个文件、第几段"，这是引用溯源的基础。"""
    (tmp_path / "b.txt").write_text("第二份文档的内容，说的是保修两年整机质保。" * 2, encoding="utf-8")
    (tmp_path / "a.txt").write_text("第一份文档的内容，说的是电池续航四十五天。" * 2, encoding="utf-8")

    chunks = rag.load_chunks(str(tmp_path))
    assert chunks
    assert {c.source for c in chunks} == {"a.txt", "b.txt"}
    # 文件名排序 → a.txt 的片段在前，且每个文件内序号从 0 连续递增
    assert chunks[0].source == "a.txt"
    assert [c.index for c in chunks if c.source == "b.txt"] == list(
        range(len([c for c in chunks if c.source == "b.txt"]))
    )


def test_empty_folder_returns_empty_list(tmp_path):
    """空目录不报错，返回空列表；空知识库的"用户可见提示"交给上层处理。"""
    assert rag.load_chunks(str(tmp_path)) == []


def test_knowledge_fingerprint_changes_with_file(tmp_path):
    """指纹必须随文件变化，否则 Streamlit 缓存会一直返回旧索引。

    注意指纹用的是"文件名 + 字节数 + 修改时间"，不是内容哈希：
    正常编辑（改字数/改 mtime）一定变；理论上"字数完全一样且 mtime 被刻意还原"
    的改动识别不出来——为了每 12KB 的文档做哈希而拖慢每次刷新，不值得。
    """
    path = tmp_path / "doc.txt"
    path.write_text("第一版内容，足够长足够长足够长足够长。", encoding="utf-8")
    before = rag.knowledge_fingerprint(str(tmp_path))
    path.write_text("第二版内容改过了，字数也变了，足够长足够长足够长足够长。", encoding="utf-8")
    after = rag.knowledge_fingerprint(str(tmp_path))
    assert before != after
    assert rag.knowledge_fingerprint(str(tmp_path)) == after  # 同一状态必须稳定


def test_knowledge_fingerprint_empty_folder(tmp_path):
    assert rag.knowledge_fingerprint(str(tmp_path)) == "empty"
