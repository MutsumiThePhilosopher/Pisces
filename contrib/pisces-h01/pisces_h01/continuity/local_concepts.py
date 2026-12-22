"""Small offline concept and subword vectors for the isolated stdlib controller.

Inputs are a single permission-filtered page. Fixed axes keep different pages
comparable. Never train, cache text, read files or initiate network access.
This is a bounded bilingual lexicon, not a general sentence transformer.
"""

import math
import re
import unicodedata
from collections import Counter
from zlib import crc32

_AXES = (
    "阅读 读书 看书 书籍 翻阅 浏览 阅览 重读 读完 书本 翻书 读过 翻看 "
    "reading read book books reread browse reader",
    "借阅 借书 外借 借出 借还 借来 归还 还书 借走 借到 "
    "borrow borrowed borrowing lending loan lend lent",
    "图书馆 藏书 书架 馆藏 阅览室 书库 书橱 library bookshelf libraries",
    "草稿 初稿 工作稿 底稿 稿件 手稿 文稿 稿子 草案 底本 初版 修订稿 draft drafts manuscript",
    "引文 引用 出处 来源 参考资料 援引 引述 引自 取自 出自 来自 原出处 文献 参考书 "
    "citation citations source reference provenance quote quotation cite",
    "原文 逐字 原话 原始资料 原句 原始记录 原始数据 原始文件 verbatim original primary",
    "查证 核验 核对 确认 校验 复核 核实 查实 对照 验证 查验 求证 比对 证实 "
    "verify verification validate confirmation factcheck check corroborate",
    "预测 预报 预期 预判 预计 预估 推断 估计 预言 "
    "forecast forecasts prediction predict expected anticipate estimate projection",
    "结果 结局 成效 成果 收获 产出 结论 输出 outcome results result conclusion finding",
    "反例 证伪 反证 反驳 falsify counterexample contradict refute",
    "推测 猜想 假设 假说 设想 假定 猜测 hypothesis conjecture assumption hypotheses",
    "探索 发现 好奇 发掘 探究 研究 探索性 好奇心 "
    "explore exploration discovery curiosity discover investigate research",
    "无聊 乏味 厌倦 枯燥 烦闷 无趣 没意思 厌烦 腻了 厌了 "
    "bored boredom tedious monotony boring tedium",
    "相同 重复 循环 反复 重看 反反复复 反反覆覆 打转 绕圈 兜圈 重来 重做 重复性 重复劳动 一遍遍 "
    "repetition repeated duplicate loop repeat repetitive redundant recurrence recurring",
    "进展 进度 进步 推进 完成度 成果进度 进展情况 有所推进 progress advancement advance ongoing",
    "动机 目的 意图 打算 想法 计划意图 初衷 用意 缘起 想做 想干 干嘛 要做 意向 "
    "intention motivation purpose intent intend aim motive",
    "回忆 记忆 记得 想起 想起来 想不起来 回想 记不记得 遗忘 忘记 忘了 追忆 记住 找回 "
    "recall memory memories remember recollect forget forgotten forgot remind",
    "查找 检索 搜索 搜寻 查询 搜到 搜过 搜一搜 寻找 找到 找回资料 查到 查过 查下 翻查 搜集 查阅 查一查 找一找 "
    "search lookup retrieval retrieve find found seek sought",
    "上网 网页 网站 互联网 网络 联网 互联网上 网上 在线 网址 网页资料 上过网 "
    "website webpage internet web online url",
    "聊天 对话 交谈 会话 聊过 谈话 聊到 讨论 说过 谈到 "
    "conversation dialogue chat talk discuss discussion spoke conversations",
    "消息 来信 信息 私信 收件 短信 信件 留言 发言 发来 来讯 收信 "
    "message messages inbox mail dm notification email",
    "分享 告诉 交流 沟通 传达 转告 讲给 告知 说给 share sharing communicate tell told",
    "计划 安排 日程 规划 打算安排 日程表 待办 接下来 下一步 将要 准备做 准备去 "
    "plan plans planning schedule next roadmap agenda",
    "任务 工作 事项 干活 活儿 办事 做事 手头 待办事项 职责 差事 在做 忙活 忙着 进行中 正在做 正在干 在忙 做着 处理事务 忙于 着手 从事 "
    "task work project tasks job assignment activity busy doing workload",
    "休息 睡眠 睡觉 入睡 歇会 歇息 休整 暂歇 sleep rest nap relax asleep",
    "气象 天气 天气预报 气候 天气情况 气象情况 weather meteorology climate",
    "降水 下雨 降雨 雨水 雨天 雨量 降水量 雨季 暴雨 小雨 阵雨 雨伞 "
    "rain rainy rainfall precipitation drizzle shower umbrella",
    "温度 气温 冷暖 高温 低温 temperature temperatures degrees",
    "行星 天文 星球 星空 星体 天体 天文观测 planet astronomy planets astronomical planetary",
    "星系 银河 恒星 galaxy stars stellar",
    "潮汐 海洋 大海 海水 海浪 海边 潮水 波浪 海岸 海面 ocean sea tides tide shore coast wave",
    "湖泊 湖水 湖面 lake lakes",
    "花草 植物 植被 树木 plant vegetation plants",
    "动物 生物 野生 wildlife animals animal",
    "旅行 出行 旅游 trip travel journey",
    "列车 火车 铁路 train rail railway",
    "价格 费用 花费 成本 计费 花销 花钱 收费 支出 开销 价钱 付费 计价 多少钱 账单 "
    "cost price charges expense charge spend spent payment paid pricing fee bill",
    "额度 预算 限额 经费 余额 余款 配额 可用额度 可用资金 结余 "
    "budget quota allowance balance funds",
    "消耗 用量 使用量 耗费 使用情况 消耗量 用了 usage consumption consume consumed",
    "照片 图片 图像 图画 相片 画面 截图 影像 拍照 "
    "image picture photograph photo snapshot screenshot",
    "音乐 乐曲 歌曲 音频 music song melody audio",
    "软件 程序 代码 脚本 编程 源码 源代码 应用程序 代码段 "
    "software program code programming script application implementation",
    "超时 逾时 到期 过期 超过时限 超出时限 等太久 timeout expired deadline expiry expire overdue",
    "错误 故障 异常 失败 失误 报错 出错 出问题 毛病 不正常 出故障 差错 缺陷 "
    "failure error fault exception bug fail crash issue problem broken",
    "修理 修复 修正 改正 修补 改好 修好 解决 纠正 处理好 "
    "repair fix patch correction resolve solve fixed repaired",
    "试验 实验 测试 验收 检验 自测 复测 演练 回归测试 对照实验 实测 "
    "experiment test trial testing evaluate evaluation validation",
    "变化 改变 更新 修改 变更 改动 改写 修订 变动 改了 改过 改改 调整 版本改动 "
    "change changed revision update revise edit modify modification altered",
    "等待 等候 待机 等人 等着 等了 等一等 等一会儿 在等 待命 wait waiting idle await pending",
    "当前 现在 此刻 目前 正在 近来 最近 刚才 眼下 这会儿 这阵子 刚刚 现阶段 "
    "now current currently recent lately",
    "时间 日期 时刻 时间戳 何时 什么时候 时间点 时长 time date timestamp timing",
    "原因 因果 缘由 理由 为何 为什么 怎么回事 缘故 因为 因果关系 reason cause why",
    "联系 关系 关联 连接 相关 相关性 "
    "connection relation link association relationship connect related",
    "回复 回答 回信 回话 答复 回应 补答 答话 回了 回过 回音 reply response respond answer replied",
    "发送 发出 发给 投递 送达 送出 接收 接到 收到 推送 send sent deliver delivery receive received",
    "笔记 记录 记下 记下来 写下 日志 手记 备忘 存档 归档 留档 记载 保存 "
    "note log record archive save",
    "写作 撰写 创作 写稿 写完 续写 文本 文章 段落 章节 前言 "
    "write wrote written writing text article passage",
    "位置 地方 哪里 哪儿 所在 在哪 地址 地点 location place where",
    "状态 情况 现状 运行中 运转 运行 status state running active",
    "继续 延续 接着 接续 恢复 重启 重新开始 continue resume restart restore recover",
    "停止 终止 中断 暂停 结束 关掉 停机 stop pause halt interrupt interruption",
    "证据 依据 凭据 论据 佐证 evidence proof support",
    "已完成 完成 做完 搞定 成功 完毕 结束了 完结 finish complete successful success done",
    "之前 以前 过去 先前 当时 上次 历史 早先 以往 曾经 previous earlier prior history past",
    "文件 文档 文件夹 目录 路径 内容列表 file folder document directory catalogue",
    "新内容 新鲜 不同 有意思 新事物 新东西 新颖 兴趣 感兴趣 novel novelty interesting interest new",
    "耗时 用时 多久 要多长 延迟 速度 快慢 过慢 latency duration speed delay elapsed",
    "对比 区别 差别 差异 比较 异同 比较一下 compare comparison difference",
)
_WORDS = {word: i for i, words in enumerate(_AXES) for word in words.split()}
# The CJK aliases are literal, and all have at least two characters. Index
# them by the same bigrams we already extract. The index contains vocabulary
# only: no text, source identifiers, or state crosses a call or a page.
_PREFIXES = {}
for _word in sorted(_WORDS):
    if not _word.isascii():
        _PREFIXES.setdefault(_word[:2], []).append(_word)
_TOKEN = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+")
_SIZE = 512


# Inflections inherit an axis only from an already known complete English word.
# Keep CJK phrases separate from the character n-grams, including for mixed text.
def _english(word):
    if word in _WORDS:
        return word
    if len(word) < 4:
        return None
    if word.endswith(("ies", "ied")) and word[:-3] + "y" in _WORDS:
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if not word.endswith(suffix):
            continue
        stem = word[: -len(suffix)]
        candidates = [stem]
        if suffix in ("ed", "ing"):
            candidates.append(stem + "e")
            if len(stem) >= 4 and stem[-1] == stem[-2]:
                candidates.append(stem[:-1])
        for option in candidates:
            if len(option) >= 3 and option in _WORDS:
                return option
    return None


# Narrow patterns cover short phrases in which the word is split by a classifier,
# particle, or inflection. Do not equate every occurrence of 书 or 忙 with a cue.
_MODIFIER = r"(?:[过了完着到]|一|两|几|这|那|本|册|部|一下){0,5}"
_CUES = tuple(
    (_WORDS[axis], tokens, re.compile(pattern))
    for axis, tokens, pattern in (
        ("read", "书刊志说", rf"(?:读|翻|看|阅|借|还|查){_MODIFIER}(?:书|小说|刊物|杂志)"),
        (
            "borrow",
            "借还",
            rf"(?:借|还){_MODIFIER}(?:书|小说|刊物|杂志)|借(?:一|两|几|这|那)?本(?!领|来|身)",
        ),
        ("task", "忙", r"(?<!匆)忙(?:着|些|什么|哪|啥|不忙)|(?:在|正|手头)忙"),
        ("change", "改", r"(?:改|修)(?:改|写|编|一改|一下|完)"),
        (
            "search",
            ("查", "搜", "找", "look"),
            r"(?:查|搜|找)(?:一下|一遍|过|下|到|出来)|\blook(?:ed|ing|s)?\s+up\b",
        ),
        (
            "budget",
            "钱资款",
            r"(?:钱|资金|余款)(?:还|有|能|可)?剩|(?:剩|可用)(?:下|余|的|了|多少){0,3}(?:钱|经费|资金)",
        ),
        ("cost", "钱", r"(?:花|付|收)(?:费|了|多少|过){0,2}钱"),
        (
            "timeout",
            ("不及", "没", "tim"),
            r"(?:来不及|没能及时|迟迟没)(?:返回|响应|完成|答复)|\btim(?:e|ed|ing)\s+out\b",
        ),
    )
)
_STOP = frozenset(
    "the and for this that are with from they were was have has you your how what who would should".split()
)
_GENERAL = frozenset(_WORDS[w] for w in ("now", "time", "where", "new"))


def _vector(text):
    text = unicodedata.normalize("NFKC", text[:4096]).casefold()
    axes = set()
    pieces = Counter()
    english = Counter()
    for word in _TOKEN.findall(text):
        if word.isascii():
            english[word] += 1
        else:
            pieces.update([word[i : i + 2] for i in range(len(word) - 1)])
    for word, count in english.items():
        lemma = _english(word)
        if lemma is not None:
            axes.add(_WORDS[lemma])
        elif len(word) > 2 and word not in _STOP:
            pieces[word] = count
    for bigram in pieces.keys() & _PREFIXES.keys():
        for term in _PREFIXES[bigram]:
            if len(term) == 2 or term in text:
                axes.add(_WORDS[term])
    for axis, triggers, pattern in _CUES:
        if axis not in axes and any(token in text for token in triggers) and pattern.search(text):
            axes.add(axis)
    v = [0.0] * (len(_AXES) + _SIZE)
    # A generic time or location alone should not clear the .35 match
    # threshold when a different topic is also present.
    specific = bool(axes - _GENERAL)
    for i in axes:
        v[i] = 0.3 if i in _GENERAL and specific else 1.0
    for token, count in pieces.most_common(160):
        # A single shared bucket cannot give two unrelated one-term inputs
        # a semantic match. Use three independent ten-bit slices.
        n = crc32(token.encode())
        for offset in (0, 10, 20):
            part = n >> offset
            v[len(_AXES) + part % _SIZE] += math.copysign(
                1.0 + math.log(count), 1 if part & _SIZE else -1
            )
    norm = math.hypot(*v[len(_AXES) :])
    if axes and norm:
        # Preserve lexical detail, without drowning the common concept in
        # short paraphrases whose only other words are grammatical particles.
        tail = 0.55 if len(text) <= 96 else 0.75
        scale = tail * math.hypot(*v[: len(_AXES)]) / norm
        v[len(_AXES) :] = [x * scale for x in v[len(_AXES) :]]
    return v


def encode(texts):
    return [_vector(text) for text in texts]
