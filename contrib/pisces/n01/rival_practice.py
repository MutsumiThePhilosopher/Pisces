"""Additional teacher utterances for practice only.

Independently vary the wording of a notice, keeping the speaker and
the outcome. No run-time matching tables. Derived strictly from training
subjects. There is no copying an evaluation subject or a test sentence.
"""
from dataclasses import replace
from random import Random

from . import encounters


ANNOUNCEMENT = (
    "有关{g}的消息出来了。{d}。",
    "{g}，最新日程写的是{d}。",
    "刚得到确认，{g}的安排是{d}。",
    "时间通知，{d}，请参加{g}的各位留意。",
    "{d}，这是刚从{g}那边得到的消息。",
    "日历里{g}这一项更新到了{d}。",
    "刚看到{g}的通告，{d}。",
    "{g}明确回复了。{d}。",
)
UNCERTAIN = (
    "{g}的事需要另选一天，选好之后另行通知。",
    "{g}哪天办，暂时没有结果。",
    "先把{g}的那天从日历里拿掉，等重新安排。",
    "暂时空着吧，{g}还在确认场地。",
    "关于{g}，新的日子还没消息。",
    "目前没有敲定{g}的时间。",
    "{g}的具体时间正在协调中。",
    "刚才的公告没写{g}的日期。",
)
RUMOR = (
    "{g}是{d}吧？{p}自己也不太确定。",
    "据{p}推测，{g}多半在{d}。",
    "{p}跟我说起{g}，他估摸着是{d}。",
    "{g}，{p}记得是{d}。",
    "{p}倒是听人说过{d}办{g}。",
    "我问了{p}，他印象里{g}是{d}。",
)
ASIDE = ("你要的材料已经传完了。","刚才在路上。","你好，麻烦稍等一会。",
         "明天有雨，出门带伞。","我今天用手机回你。","软件需要重启。")


def render(message,rng):
    if message.group<0:
        return replace(message,visible=rng.choice(ASIDE))
    options = RUMOR if message.role==2 else UNCERTAIN if message.day==7 else ANNOUNCEMENT
    line = rng.choice(options).format(g=encounters.IDENTITIES["fit"][message.group],
                                     p=encounters.PARTIES["fit"][message.group],
                                     d=encounters.WORDS[message.day])
    return replace(message,visible=line)


def vary(material,seed,probability=.75):
    rng = Random(seed)
    for episode in material:
        events = tuple(render(m,rng) if rng.random()<probability else m for m in episode.messages)
        yield replace(episode,messages=events)


def revise_training(message,rng):
    """Different result for the same observation, including initial uncertainty."""
    if message.group<0:
        return render(message,rng)
    if message.role!=2 and (rng.random()<.34 or message.day!=7 and rng.random()<.2):
        day = 7
    else:
        day = rng.randrange(7)
    # An initial proposal can also give no date at all. Role is a property
    # of the sequence, never mentioned to the learner or the text encoder.
    role = 1 if day==7 else message.role
    style = rng.randrange(2)
    raw = encounters.message("fit",message.group,role,day,style,message.dt)
    return replace(raw,role=message.role)


def counter_updates(material,seed):
    rng = Random(seed)
    for episode in material:
        events = tuple(revise_training(m,rng) for m in episode.messages)
        target = tuple(events[j].day for j in episode.positions)
        yield replace(episode,messages=events,targets=target)
