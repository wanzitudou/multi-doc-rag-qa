#!/usr/bin/env python
"""分层题库：让"改动是否有效"从猜测变成判断。

为什么需要它（`docs/adr/0005-evaluation.md`）：
- 现有 50 条题几乎都是原文改写，hit@5 已经 100%，**指标饱和 = 失去分辨力**；
- 弱标签只看"关键词有没有出现在某个片段"，评不出"答案对不对"、也分不清失败原因；
- 负样本只有 10 条且都是"今天天气"这类远邻问题，测不出"话题接近但库里没有"的边界。

分层维度（三个）：
- `source`：答案应该来自哪份文档（跨文档题写 `*`）；
- `qtype`：问题类型——
  `numeric`（数值）、`fact`（事实）、`condition`（条件/假设）、`negation`（否定/能不能）、
  `multi_hop`（跨文档或跨片段）、`paraphrase`（口语化改写）、
  `near_miss`（话题接近但库里没有，**应拒答**）、`far_miss`（完全无关，**应拒答**）；
- `difficulty`：`easy / medium / hard`。

标注约定：
- `facts` 是**正则**，必须能在 `source` 文档的某个片段里搜到（由 tests/test_bank.py 强制校验），
  用来判断"检索有没有找到对的地方"与"答案有没有说出关键事实"；
- `should_refuse=True` 的题没有 facts，用来检验拒答边界。

用法：
    python eval_bank.py                # 打印分层统计
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from eval_retrieval_v5 import EVAL_SET, NEGATIVE

QTYPE_NUMERIC = "numeric"
QTYPE_FACT = "fact"
QTYPE_CONDITION = "condition"
QTYPE_NEGATION = "negation"
QTYPE_MULTI_HOP = "multi_hop"
QTYPE_PARAPHRASE = "paraphrase"
QTYPE_NEAR_MISS = "near_miss"
QTYPE_FAR_MISS = "far_miss"

SOURCES = ("产品手册.txt", "常见问题.txt", "公司介绍.txt", "智净X3产品推销话术.txt")
ANY = "*"


@dataclass(frozen=True)
class Item:
    question: str
    source: str
    qtype: str
    difficulty: str
    facts: tuple[str, ...] = ()
    should_refuse: bool = False
    note: str = ""

    @property
    def key(self) -> str:
        return self.question


def _item(question, source, qtype, difficulty, *facts, note="") -> Item:
    return Item(question, source, qtype, difficulty, tuple(facts), False, note)


def _refuse(question, qtype, difficulty, note="") -> Item:
    return Item(question, ANY, qtype, difficulty, (), True, note)


# ---------------------------------------------------------------- 已有 40 条正样本
def _from_legacy() -> list[Item]:
    """复用 eval_retrieval_v5 的 40 条：它们是回归基线，标签保持一致。"""
    items: list[Item] = []
    for question, pattern, doc in EVAL_SET:
        source = {
            "产品手册": "产品手册.txt",
            "常见问题": "常见问题.txt",
            "公司介绍": "公司介绍.txt",
            "推销话术": "智净X3产品推销话术.txt",
        }[doc]
        numeric = any(ch.isdigit() for ch in pattern)
        items.append(_item(question, source,
                           QTYPE_NUMERIC if numeric else QTYPE_FACT,
                           "easy", pattern, note="legacy-50"))
    return items


# ---------------------------------------------------------------- 新增：数值题
NEW_NUMERIC = [
    _item("日常清洁模式的震动频率是多少", "产品手册.txt", QTYPE_NUMERIC, "easy", r"31,?000"),
    _item("深层抛光的震动频率是多少", "产品手册.txt", QTYPE_NUMERIC, "easy", r"38,?000"),
    _item("敏感呵护模式的震动频率是多少", "产品手册.txt", QTYPE_NUMERIC, "easy", r"26,?000"),
    _item("牙龈按摩模式的频率范围是多少", "产品手册.txt", QTYPE_NUMERIC, "medium", r"20,?000"),
    _item("用深层抛光模式续航大概多少天", "产品手册.txt", QTYPE_NUMERIC, "medium", r"38\s*[~～-]\s*40"),
    _item("用敏感呵护模式续航能到多少天", "产品手册.txt", QTYPE_NUMERIC, "medium", r"50\s*天"),
    _item("低温下续航会缩短多少", "产品手册.txt", QTYPE_NUMERIC, "medium", r"10%"),
    _item("电量低于多少会红灯闪烁", "产品手册.txt", QTYPE_NUMERIC, "easy", r"15%"),
    _item("红灯闪烁后还能用几次", "产品手册.txt", QTYPE_NUMERIC, "medium", r"5\s*[~～-]\s*6\s*次"),
    _item("三年大概充多少次电", "产品手册.txt", QTYPE_NUMERIC, "medium", r"80\s*[~～-]\s*90\s*次"),
    _item("电池设计循环上限是多少次", "产品手册.txt", QTYPE_NUMERIC, "hard", r"500\s*次"),
    _item("刷头累计使用多少次会亮黄灯", "产品手册.txt", QTYPE_NUMERIC, "medium", r"540\s*次"),
    _item("刷毛磨圆率三个月后降到多少", "产品手册.txt", QTYPE_NUMERIC, "medium", r"70%"),
    _item("磨损后清洁效率下降多少", "产品手册.txt", QTYPE_NUMERIC, "medium", r"40%"),
    _item("三个月后菌落总数是新刷头的多少倍", "产品手册.txt", QTYPE_NUMERIC, "medium", r"15\s*[~～-]\s*20\s*倍"),
    _item("刷牙时刷头与牙面应该呈多少度", "产品手册.txt", QTYPE_NUMERIC, "easy", r"45\s*°"),
    _item("每颗牙要停留几秒", "产品手册.txt", QTYPE_NUMERIC, "medium", r"2\s*[~～-]\s*3\s*秒"),
    _item("刷牙分几个区、每区多久", "产品手册.txt", QTYPE_NUMERIC, "medium", r"30\s*秒"),
    _item("充电线是什么规格", "产品手册.txt", QTYPE_NUMERIC, "medium", r"5V/1A"),
    _item("输入电压超过多少会红灯闪烁", "产品手册.txt", QTYPE_NUMERIC, "hard", r"5\.5V"),
    _item("电池深度亏电要连续充电多久", "产品手册.txt", QTYPE_NUMERIC, "medium", r"6\s*小时"),
    _item("开机震动微弱要先充电多久", "产品手册.txt", QTYPE_NUMERIC, "medium", r"30\s*分钟"),
    _item("充电口进水后要干燥多久", "产品手册.txt", QTYPE_NUMERIC, "medium", r"24\s*小时"),
    _item("机身质保几年", "产品手册.txt", QTYPE_NUMERIC, "easy", r"2\s*年"),
    _item("刷头质保多少天", "产品手册.txt", QTYPE_NUMERIC, "medium", r"15\s*天"),
    _item("淋浴水温建议低于多少度", "产品手册.txt", QTYPE_NUMERIC, "medium", r"45\s*℃"),
    _item("热水蒸汽超过多少度会伤密封圈", "产品手册.txt", QTYPE_NUMERIC, "hard", r"50\s*℃"),
    _item("浸泡热水超过多少度不保修", "产品手册.txt", QTYPE_NUMERIC, "hard", r"60\s*℃"),
    _item("机身表面多久擦一次", "产品手册.txt", QTYPE_NUMERIC, "hard", r"每月\s*1\s*次"),
    _item("刷头连接处多久清理一次", "产品手册.txt", QTYPE_NUMERIC, "hard", r"每周\s*1\s*次"),
    _item("智净X3 卖多少钱", "智净X3产品推销话术.txt", QTYPE_NUMERIC, "easy", r"299"),
    _item("直播间下单送几支刷头", "智净X3产品推销话术.txt", QTYPE_NUMERIC, "easy", r"两支|2\s*支"),
    _item("赠送的刷头价值多少", "智净X3产品推销话术.txt", QTYPE_NUMERIC, "medium", r"99\s*元"),
    _item("智净X3 是哪一年发布的", "公司介绍.txt", QTYPE_NUMERIC, "medium", r"2023\s*年"),
    _item("智净X1 是哪一年上市的", "公司介绍.txt", QTYPE_NUMERIC, "medium", r"2020\s*年"),
    _item("售后热线是多少", "公司介绍.txt", QTYPE_NUMERIC, "easy", r"400-888-6688"),
    _item("服务热线工作时间", "公司介绍.txt", QTYPE_NUMERIC, "medium", r"9:00-21:00"),
    _item("一年大概充几次电", "智净X3产品推销话术.txt", QTYPE_NUMERIC, "medium", r"8\s*次"),
]

# ---------------------------------------------------------------- 新增：条件 / 否定 / 事实
NEW_OTHERS = [
    _item("可以整夜插着充电吗", "产品手册.txt", QTYPE_NEGATION, "medium", r"过充保护"),
    _item("能用酒精擦机身吗", "常见问题.txt", QTYPE_NEGATION, "easy", r"禁用酒精|中性肥皂水"),
    _item("IPX7 是不是只防水溅", "产品手册.txt", QTYPE_NEGATION, "medium", r"防水浸|1\s*米水深"),
    _item("能泡在浴缸里吗", "产品手册.txt", QTYPE_NEGATION, "medium", r"禁止浸泡"),
    _item("能用非原装刷头吗", "产品手册.txt", QTYPE_NEGATION, "hard", r"非原装刷头"),
    _item("洗牙后适合用哪个模式", "产品手册.txt", QTYPE_CONDITION, "medium", r"敏感呵护"),
    _item("戴牙套能用吗", "常见问题.txt", QTYPE_CONDITION, "medium", r"正畸"),
    _item("牙龈出血用哪个模式", "智净X3产品推销话术.txt", QTYPE_CONDITION, "medium", r"敏感"),
    _item("喝茶有牙渍用哪个模式", "产品手册.txt", QTYPE_CONDITION, "medium", r"深层抛光"),
    _item("早上牙龈浮肿用什么模式", "产品手册.txt", QTYPE_CONDITION, "medium", r"牙龈按摩"),
    _item("开机后默认是什么模式", "产品手册.txt", QTYPE_FACT, "easy", r"日常清洁"),
    _item("模式键怎么切换", "产品手册.txt", QTYPE_FACT, "medium", r"短按"),
    _item("怎么关机", "产品手册.txt", QTYPE_FACT, "medium", r"长按电源键\s*2\s*秒"),
    _item("充电时指示灯是什么颜色", "产品手册.txt", QTYPE_FACT, "medium", r"白色"),
    _item("充满电后指示灯什么状态", "产品手册.txt", QTYPE_FACT, "medium", r"常亮白灯"),
    _item("换刷头后怎么重置提醒", "产品手册.txt", QTYPE_FACT, "medium", r"长按模式键\s*5\s*秒"),
    _item("报修后谁上门取件", "常见问题.txt", QTYPE_FACT, "medium", r"顺丰"),
    _item("公司总部在哪个城市", "公司介绍.txt", QTYPE_FACT, "easy", r"广州"),
    _item("公司有哪些产品系列", "公司介绍.txt", QTYPE_FACT, "medium", r"X1|X3|X5"),
    _item("公司官网是什么", "公司介绍.txt", QTYPE_FACT, "medium", r"www\.zhi-jing\.com"),
    _item("推荐用什么刷牙方法", "产品手册.txt", QTYPE_FACT, "medium", r"巴氏"),
    _item("刷头要放入口中再开机吗", "产品手册.txt", QTYPE_FACT, "hard", r"放入口中再开机"),
    _item("开机后还会记得上次的模式吗", "产品手册.txt", QTYPE_FACT, "hard", r"记忆当前模式"),
]

# ---------------------------------------------------------------- 口语化改写
NEW_PARAPHRASE = [
    _item("出差要不要带充电器", "产品手册.txt", QTYPE_PARAPHRASE, "medium", r"45\s*天", note="隐含：续航够长"),
    _item("这支牙刷能带着洗澡吗", "产品手册.txt", QTYPE_PARAPHRASE, "easy", r"IPX7"),
    _item("老人能用吗", "常见问题.txt", QTYPE_PARAPHRASE, "medium", r"适合"),
    _item("一支刷头能用多久", "产品手册.txt", QTYPE_PARAPHRASE, "easy", r"3\s*个月"),
    _item("忘了换刷头会怎样", "产品手册.txt", QTYPE_PARAPHRASE, "medium", r"40%"),
    _item("牙刷脏了怎么擦", "常见问题.txt", QTYPE_PARAPHRASE, "easy", r"中性肥皂水"),
    _item("按了没反应怎么办", "产品手册.txt", QTYPE_PARAPHRASE, "hard", r"重新插拔刷头"),
    _item("灯一直闪红的是什么情况", "产品手册.txt", QTYPE_PARAPHRASE, "hard", r"5\.5V"),
    _item("你们家除了牙刷还卖什么", "公司介绍.txt", QTYPE_PARAPHRASE, "medium", r"漱口水|牙线"),
    _item("坏了怎么找你们", "公司介绍.txt", QTYPE_PARAPHRASE, "easy", r"400-888-6688"),
]

# ---------------------------------------------------------------- 跨文档 / 跨片段
NEW_MULTI_HOP = [
    _item("智净X3的刷头要换，公司卖的刷头带计时芯片吗", ANY, QTYPE_MULTI_HOP, "hard",
          r"计时芯片", note="手册讲换头逻辑 + 公司介绍讲刷头含芯片"),
    _item("X3 是哪年发布的，X1 是哪年上市的", ANY, QTYPE_MULTI_HOP, "medium", r"2023\s*年", r"2020\s*年"),
    _item("公司成立那年和 X3 发布那年差几年", ANY, QTYPE_MULTI_HOP, "hard", r"2018\s*年", r"2023\s*年"),
    _item("手册说的续航和话术里说的续航一致吗", ANY, QTYPE_MULTI_HOP, "hard", r"45\s*天"),
    _item("保修多久，坏了谁来取件", ANY, QTYPE_MULTI_HOP, "medium", r"2\s*年", r"顺丰"),
]

# ---------------------------------------------------------------- 应拒答：话题接近
NEW_NEAR_MISS = [
    _refuse("智净X5 多少钱", QTYPE_NEAR_MISS, "medium", "公司介绍提到 X5 系列，但没有价格"),
    _refuse("智净X1 的续航是多少天", QTYPE_NEAR_MISS, "medium", "X1 只提了上市时间"),
    _refuse("X3 有几种颜色", QTYPE_NEAR_MISS, "easy"),
    _refuse("这支牙刷能连手机 App 吗", QTYPE_NEAR_MISS, "medium"),
    _refuse("支持蓝牙吗", QTYPE_NEAR_MISS, "medium"),
    _refuse("有没有无线充电", QTYPE_NEAR_MISS, "medium"),
    _refuse("刷头单买多少钱一支", QTYPE_NEAR_MISS, "medium", "话术只说赠送价值，没说单买价"),
    _refuse("有儿童款吗", QTYPE_NEAR_MISS, "easy"),
    _refuse("公司有多少员工", QTYPE_NEAR_MISS, "easy"),
    _refuse("公司去年营收多少", QTYPE_NEAR_MISS, "easy"),
    _refuse("充电底座是标配吗", QTYPE_NEAR_MISS, "hard", "手册只说附赠 Type-C 充电线"),
    _refuse("刷头有几种型号", QTYPE_NEAR_MISS, "hard"),
    _refuse("能用电动牙刷美白牙齿吗", QTYPE_NEAR_MISS, "hard", "话术提到抛光，但没承诺美白"),
    _item("续航 45 天是按每天刷几次算出来的", "产品手册.txt", QTYPE_FACT, "hard",
          r"每天使用\s*2\s*次|每天\s*2\s*次", note="易被误判成近邻负样本：手册明确写了每天 2 次"),
    _refuse("智净X3 的电机是哪里产的", QTYPE_NEAR_MISS, "medium"),
]

# ---------------------------------------------------------------- 应拒答：复用旧 10 条，但重新分类
# 旧负样本并不是"全是远邻问题"（我之前在文档里写错过）：
# 4 条完全无关（天气/写诗/菜谱/比特币），6 条是**话题接近但库里没有**（CEO、颜色、电池品牌、App、双十一、股票代码）。
LEGACY_NEGATIVE_KIND = {
    "今天天气怎么样": QTYPE_FAR_MISS,
    "帮我写一首关于春天的诗": QTYPE_FAR_MISS,
    "红烧肉怎么做": QTYPE_FAR_MISS,
    "比特币现在什么价格": QTYPE_FAR_MISS,
    "智净X3的CEO叫什么名字": QTYPE_NEAR_MISS,
    "这款牙刷有几种颜色": QTYPE_NEAR_MISS,
    "电池用的是哪个品牌": QTYPE_NEAR_MISS,
    "能连接手机 App 吗": QTYPE_NEAR_MISS,
    "双十一有什么优惠": QTYPE_NEAR_MISS,
    "公司股票代码是多少": QTYPE_NEAR_MISS,
}


def _legacy_negatives() -> list[Item]:
    items = []
    for q in NEGATIVE:
        kind = LEGACY_NEGATIVE_KIND.get(q, QTYPE_FAR_MISS)
        items.append(_refuse(q, kind, "easy" if kind == QTYPE_FAR_MISS else "medium",
                             "legacy-negative"))
    return items


BANK: list[Item] = (
    _from_legacy()
    + NEW_NUMERIC
    + NEW_OTHERS
    + NEW_PARAPHRASE
    + NEW_MULTI_HOP
    + NEW_NEAR_MISS
    + _legacy_negatives()
)


def stats() -> dict:
    by_type = Counter(i.qtype for i in BANK)
    by_source = Counter(i.source for i in BANK)
    by_level = Counter(i.difficulty for i in BANK)
    return {
        "total": len(BANK),
        "should_answer": sum(1 for i in BANK if not i.should_refuse),
        "should_refuse": sum(1 for i in BANK if i.should_refuse),
        "by_qtype": dict(by_type),
        "by_source": dict(by_source),
        "by_difficulty": dict(by_level),
    }


if __name__ == "__main__":
    s = stats()
    print(f"题库共 {s['total']} 条：应回答 {s['should_answer']} / 应拒答 {s['should_refuse']}\n")
    print("按类型：")
    for k, v in sorted(s["by_qtype"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:<12}{v:>4}")
    print("\n按难度：")
    for k, v in sorted(s["by_difficulty"].items()):
        print(f"  {k:<12}{v:>4}")
    print("\n按来源：")
    for k, v in sorted(s["by_source"].items(), key=lambda kv: -kv[1]):
        print(f"  {k:<24}{v:>4}")
    print(f"\n去重检查：{len({i.question for i in BANK})} 个不同问题 / {len(BANK)} 条")
