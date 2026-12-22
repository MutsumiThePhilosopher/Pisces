"""Small offline concept and subword vectors for the isolated stdlib controller.

Inputs are a single permission-filtered page. Fixed axes keep different pages
comparable. Never train, cache text, read files or initiate network access.
This is a bounded bilingual lexicon, not a general sentence transformer.
"""
from collections import Counter
import math
import re
import unicodedata
from zlib import crc32

_AXES = (
    "阅读 读书 看书 书籍 reading read book books",
    "借阅 借书 外借 借出 borrow borrowed borrowing lending loan",
    "图书馆 藏书 书架 library bookshelf libraries",
    "草稿 初稿 工作稿 底稿 draft drafts manuscript",
    "引文 引用 出处 来源 参考资料 citation citations source reference provenance",
    "原文 逐字 原话 原始资料 verbatim original primary",
    "查证 核验 核对 确认 校验 复核 verify verification validate confirmation",
    "预测 预报 预期 预判 forecast forecasts prediction predict expected",
    "结果 结局 成效 outcome results result",
    "反例 证伪 反证 反驳 falsify counterexample contradict refute",
    "推测 猜想 假设 假说 hypothesis conjecture assumption",
    "探索 发现 好奇 explore exploration discovery curiosity",
    "无聊 乏味 厌倦 枯燥 bored boredom tedious",
    "相同 重复 循环 反复 重看 repetition repeated duplicate loop",
    "进展 进度 进步 推进 progress advancement",
    "动机 目的 意图 打算 intention motivation purpose intent",
    "回忆 记忆 记得 想起 recall memory memories remember",
    "查找 检索 搜索 搜寻 查询 search lookup retrieval retrieve",
    "上网 网页 网站 互联网 网络 website webpage internet web online",
    "聊天 对话 交谈 会话 conversation dialogue chat",
    "消息 来信 信息 私信 收件 message messages inbox mail",
    "分享 告诉 交流 沟通 share sharing communicate",
    "计划 安排 日程 规划 plan plans planning schedule",
    "任务 工作 事项 task work project tasks",
    "休息 睡眠 睡觉 入睡 sleep rest nap",
    "气象 天气 weather meteorology",
    "降水 下雨 降雨 雨水 rain rainy rainfall precipitation",
    "温度 气温 冷暖 temperature temperatures",
    "行星 天文 星球 星空 planet astronomy planets",
    "星系 银河 恒星 galaxy stars stellar",
    "潮汐 海洋 大海 海水 海浪 ocean sea tides",
    "湖泊 湖水 湖面 lake lakes",
    "花草 植物 植被 树木 plant vegetation plants",
    "动物 生物 野生 wildlife animals animal",
    "旅行 出行 旅游 trip travel journey",
    "列车 火车 铁路 train rail railway",
    "价格 费用 花费 成本 计费 cost price charges expense",
    "额度 预算 限额 经费 budget quota allowance",
    "消耗 用量 使用量 usage consumption",
    "照片 图片 图像 图画 image picture photograph photo",
    "音乐 乐曲 歌曲 音频 music song melody audio",
    "软件 程序 代码 software program code programming",
    "超时 逾时 timeout expired",
    "错误 故障 异常 失败 failure error fault exception",
    "修理 修复 修正 改正 修补 repair fix patch correction",
    "试验 实验 测试 验收 experiment test trial testing",
    "变化 改变 更新 修改 变更 change changed revision update",
    "等待 等候 待机 wait waiting idle",
    "当前 现在 此刻 目前 now current currently",
    "时间 日期 时刻 时间戳 time date timestamp",
    "原因 因果 缘由 理由 reason cause why",
    "联系 关系 关联 连接 connection relation link association",
)
_WORDS = {w:i for i,axis in enumerate(_AXES) for w in axis.split()}
_PHRASE = re.compile("|".join(sorted((w for w in _WORDS if not w.isascii()),key=len,reverse=True)))
_TOKEN = re.compile(r"[a-z0-9]+|[\u3400-\u9fff]+")
_SIZE = 512

def _vector(text):
    text = unicodedata.normalize("NFKC", text[:4096]).casefold()
    axes = {_WORDS[w] for w in _PHRASE.findall(text)}
    pieces = Counter()
    for word in _TOKEN.findall(text):
        if word.isascii():
            if word in _WORDS:
                axes.add(_WORDS[word])
            elif len(word)>2 and word not in ("the","and","for","this","that","are","with","from"):
                pieces[word]+=1
        else:
            pieces.update(word[i:i+2] for i in range(len(word)-1))
    v = [0.]*(len(_AXES)+_SIZE)
    for i in axes:
        v[i]=1.
    for token,count in pieces.most_common(160):
        # A single shared bucket cannot give two unrelated one-term inputs
        # a semantic match. Use three independent ten-bit slices.
        n = crc32(token.encode())
        for offset in (0,10,20):
            part = n >> offset
            v[len(_AXES)+part%_SIZE]+=math.copysign(1.+math.log(count), 1 if part&_SIZE else -1)
    # A long passage with one relevant concept still retains lexical detail.
    norm = math.hypot(*v[len(_AXES):])
    if axes and norm:
        v[len(_AXES):]=[x*.75*math.sqrt(len(axes))/norm for x in v[len(_AXES):]]
    return v

def encode(texts):
    return [_vector(text) for text in texts]
