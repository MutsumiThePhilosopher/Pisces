"""A final change amid concurrent ordinary messages, with paired histories.

One branch switches the current plan to a different confirmed date. The
other withdraws the date, keeping the event open. Other views do not change.
The extra partition uses new names, speakers, wording and initial uncertainty.
"""
from dataclasses import replace
from random import Random

from . import encounters
from .rival_scene import Exchange,dialogues,locate


TOPICS = ("公益讲堂","诗歌朗读","排练课","旧书交换","公开彩排","桌游聚会",
          "园区参观","春季市集","电影放映","攀岩体验","露营小队","迎新茶会")
NAMES = ("灵灵","小凡","程叔","阿元","陶子","小京","黎姐","阿志","小禾","冯哥","小繁","贝贝")
SCHEDULE = ("场馆来信了，{topic}改到{day}。",
            "这边收到的{topic}消息是{day}见。",
            "刚才{topic}发了新安排，上面写的是{day}。")
OPENING = ("给大家说一声，{topic}排在{day}。","{topic}的活动时间定在{day}。")
OPEN = ("{topic}的日期还没定，定好会来信。",
        "{topic}还没排出具体日子。",
        "这回{topic}得等下次通知，日期暂时不清楚。")
OPINION = ("刚跟{speaker}说起{topic}，他记成了{day}。",
           "{speaker}猜{topic}大约是{day}。",
           "{topic}吗，{speaker}的印象是{day}。")
ASK = (("我想看{topic}最早报的那天，是周几？","按头一次的说法，{topic}是周几？"),
       ("按最近这次的说法，{topic}是周几？","我要去{topic}，以最后一次通知为准是周几？"),
       ("{speaker}印象里{topic}在哪天？","帮我回想一下{speaker}说的{topic}是周几。"))
FILLER = ("共享网盘换了个图标。","文件刚才传好了。","车已经停到楼下了。")


def phrase(message,style):
    if message.group<0:
        return replace(message,visible=FILLER[style%len(FILLER)])
    i = message.group
    pool = (OPINION if message.role==2 else OPEN if message.day==7
            else OPENING if message.role==0 else SCHEDULE)
    text = pool[style%len(pool)].format(topic=TOPICS[i],speaker=NAMES[i],day=encounters.WORDS[message.day])
    return replace(message,visible=text)


def question(q,style):
    text = ASK[q.role][style%2].format(topic=TOPICS[q.group],speaker=NAMES[q.group])
    return replace(q,text=text)


def twins(seed,count,novel=False):
    rng = Random(seed+1891)
    for index,item in enumerate(dialogues("test",seed,count,fresh=True)):
        at = item.positions[item.changed]
        group = item.queries[item.changed].group
        rows = list(item.messages)
        prompts = item.queries
        if novel:
            prompts = tuple(question(q,rng.randrange(2)) for q in prompts)
            rows = [phrase(replace(m,day=7) if m.role==0 and rng.random()<.35 else m,rng.randrange(3))
                    for m in rows]
        prior = [m.day for m in rows[:at] if m.group==group and m.role!=2][-1]
        revised = rng.choice([d for d in range(7) if d!=prior])
        style = rng.randrange(3 if novel else 2)
        answers = []
        for day in (revised,7):
            amended = list(rows)
            replacement = encounters.message("test",group,1,day,style%2,rows[at].dt)
            amended[at] = phrase(replacement,style) if novel else replacement
            targets = tuple(amended[locate(amended,q)].day for q in prompts)
            answers.append(Exchange(tuple(amended),prompts,item.positions,targets,
                                    item.changed,item.final_relevant))
        if rng.random()<.5:
            answers.reverse()
        yield tuple(answers)
