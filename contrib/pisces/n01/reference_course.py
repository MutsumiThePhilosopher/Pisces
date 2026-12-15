"""Generated reports for training or checking a *single* dynamic reference reader.

Fictional marks only. The semantic model receives plain questions, mentions,
and the prior names. It never receives answers, order of future motor commands,
directions, device mappings or evaluations.
"""
from random import Random

from .reference import Query


FIRST = ("风铃 溪云 环山 江湾 南屏 东泉 石桥 长乐 青河 原野 双叶 星湖 里程 晴空 新洲 沙田",
         "木兰 玫瑰 栗子 桂花 茉莉 云雀 枫林 山茶 薄荷 海棠 雪松 蓝莓 雨燕 核桃 苔藓 石榴",
         "云帆 夏至 玳瑁 谷雨 松露 跨海 橡木 白露 苜蓿 游隼 苍鹭 榆钱 纸鹤 朝霞 河谷 野渡")
COUNTS = (1536,192,384)
SEEDS = (32173,93377,723181)


def cases(phase,i):
    # Certain pairs are literally the same report and options. Only the question changes.
    paired = i%12 in (3,5) if phase==2 else i%16 in (4,7)
    rng = Random(SEEDS[phase]+(i-int(paired))*977)
    count = rng.choice((2,3,4,5) if phase<2 else (2,3,5,6,8))
    raw = rng.sample(FIRST[phase].split(),count)
    names = tuple(w+"-"+str(rng.randrange(11,99)) for w in raw)
    a,b = rng.sample(names,2)
    place,role = rng.choice((("一层","二层"),("主会场","分会场"),("这台","旁边那台"),
                             ("我的","同事的"),("教室","办公室")) if phase<2 else
                            (("舞台左侧","舞台右侧"),("仓库","库外"),("对外发布","内部校对")))
    return names,a,b,place,role,rng


def reading(phase,i,names,a,b,p,q):
    """An examiner may substitute the names of newly observed resources."""
    first = (
        (f"早上的登记是{a}，现在已经换成{b}。","目前用哪一项？",b),
        (f"现在换成{b}了，早晨一直用的是{a}。","开始用的是哪一项？",a),
        (f"之前提到的{a}是猜测。核对过了，一直是{b}。","实际是哪一项？",b),
        (f"我误把{a}写成了{b}，刚刚发现。","实际是哪一项？",a),
        (f"我误把{a}写成了{b}，刚刚发现。","纸上先前写的是哪一项？",b),
        (f"有人想从{a}换到{b}，到现在也没换。","目前用哪一项？",a),
        (f"{p}这边是{a}，{q}那边是{b}。",p+"对应哪项？",a),
        (f"{p}这边是{a}，{q}那边是{b}。",q+"对应哪项？",b),
        (f"有人说是{a}，也有人说是{b}，都还没有核对。","实际是哪一项？",None),
        (f"可能是{a}。没确认，先不要下结论。","确定用的是哪一项？",None),
        (f"清单上是{a}。还没拿到原件，不能核实。","清单上记录了哪一项？",a),
        (f"我们借到的是{a}，{b}还在原来的地方。","这次借了哪一项？",a),
        (f"{b}是原版，今天改用了{a}。","改用之前是哪一项？",b),
        (f"现在用的是{a}。如果合适，明天就换{b}。","今天用哪一项？",a),
        (f"核对后确认了{a}。","最后确认的是哪一项？",a),
        (f"两边说法不一样，{a}和{b}还在核实中。","现在用哪一项？",None),
    )
    unseen = (
        (f"起初拿来的是{b}。{a}是后来临时补上的，现在只有后者在工作。","此时正在用哪个？",a),
        (f"别按老表上的{a}找，交付的是{b}，原件没动过。","该找哪份？",b),
        (f"把{a}抄成了{b}是我的疏忽。","按原件该填哪个？",a),
        (f"把{a}抄成了{b}是我的疏忽。","我最初填错成哪个？",b),
        (f"{a}和{b}摆在一排。前者留给{p}，后者留给{q}。",p+"会拿到哪个？",a),
        (f"{a}和{b}摆在一排。前者留给{p}，后者留给{q}。",q+"会拿到哪个？",b),
        (f"虽说上次是{b}，这回我亲手接上的是{a}。","这回使用哪个？",a),
        (f"想换{a}的事先搁置，现有的{b}照旧。","还在用哪个？",b),
        (f"{a}的标签脱落了。有人指着{b}说是要送来的，还要等库管回话。","最终交付哪个？",None),
        (f"{b}是我猜的。封条没拆开，谁也没见到里面的编号。","里面装的是什么？",None),
        (f"今天提交的是{b}，昨天那份{a}作废。","昨天交的哪份？",a),
        (f"没接到换货的通知，{a}和{b}都可能是实物。","能确定实物是哪一件？",None),
    )
    rows = unseen if phase==2 else first
    r = i%len(rows)
    text,question,answer = rows[r]
    return Query(tuple(names),text,question),answer,r


def examples(phase):
    for i in range(COUNTS[phase]):
        names,a,b,p,q,rng = cases(phase,i)
        question,answer,category = reading(phase,i,names,a,b,p,q)
        yield question,(len(names) if answer is None else names.index(answer)),category


def material():
    return [q for phase in range(3) for q,_,_ in examples(phase)]
