"""Independent wordings. Preflight disjoint person names before any evaluation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from . import crossed_scene,crossed_practice,crossed_grade
from .crossed_hold import DATES,PLACES
from .crossed_pack import digest
from .crossed_scene import Wording,dialect,episodes


DAYS = Wording(
    ("毕业照补拍","车队年检","职称面试","同乡会","新店试营业","击剑比赛","书画鉴赏","摄影外拍",
     "公益义诊","招聘宣讲","动物园参观","攀登训练","环保集市","志愿者说明会","校友返校","院内联欢"),
    ("小鹿","华叔","李老师","闻璟","阿豪","白姐","徐工","范总","三三","徐老师","陈屿","王钰",
     "邓老师","甜甜","江总","飞哥","钟姐","田女士","孟老师","佳音"),
    ("我把{g}的通知转过来，{d}。","{g}的时间公告上写的是{d}。","中心刚通知大家{d}去{g}。"),
    ("先不定了，{g}的时间等消息。","公告说{g}还没有确切日期。","暂未公布{g}的具体日子。"),
    ("{p}刚提了一嘴，{g}大概{d}吧。","{g}在{d}，{p}是这样记的。","{p}的记事本写着，{d}去{g}。",
     "按{p}的理解，{g}应该在{d}。"),
    (("最早那条{group}通知报的是周几？","{group}本来通知哪一天？"),
     ("我这回按正式通知去{group}，得选周几？","{group}最后的公告把时间放在哪天了？"),
     ("{friend}对{group}的印象是周几？","{group}在{friend}那儿记成哪天？",
      "说起{group}时，{friend}提的是星期几？")))
ROOMS = Wording(
    ("社团招新","安保例会","班主任培训","课本发放","家属接待","围棋复盘","售后讲解","疫苗咨询",
     "法语考试","绘本分享","讲座签到","专场招聘","口译复试","舞团招募","团建抽签","物资认领"),
    ("林女士","小尧","李工","黄总","徐宁","阿斌","刘姐","肖飞","萱萱","张医生","陈叔","韩导",
     "高远","陈老师","宋总","小乔伊","林总","阿竹","王姐","老刘"),
    ("刚才的{g}通知让到{d}。","会务定下的{g}场地是{d}。","{d}，这是办公室发布的{g}地点。"),
    ("会务说{g}在哪儿还不确定。","{g}的活动场所另行商定。","地点还没落实，{g}的场地栏先空着。"),
    ("{p}跟我讲，{g}可能是在{d}。","{p}以为{g}集合地是{d}。","{g}要去{d}，我听{p}这么说的。",
     "问了{p}，他记得{g}约在{d}。"),
    (("第一次通知把{group}地点写在哪儿？","最开始说在哪里办{group}？"),
     ("{group}目前正式定的地方是哪里？","{group}按新通知去哪儿？"),
     ("记得{friend}说{group}是在哪里吗？","{group}要去哪儿，{friend}是怎么讲的？",
      "我想知道{friend}说过的{group}场所。")),
    ("文体中心","西馆","科技楼","多功能厅","行政楼","食堂","演播室"))


def speakers():
    old = dialect("fit")
    labels = Wording(old.topics,old.names,("{g}",)*len(old.plans),("{g}",)*len(old.pending),
                     ("{p}",)*len(old.reports),old.questions)
    groups = crossed_practice.renaming(episodes(labels,15986,4096),8021)
    return {text for pair in groups for text,_ in pair[0].observations if text not in old.topics}


def exposure():
    names = speakers()
    used = names|set(dialect("fit").names+dialect("dev").names+DATES.names+PLACES.names)
    assert not (set(DAYS.names)&set(ROOMS.names))
    return len(names),sorted(used&set(DAYS.names+ROOMS.names))


def material(mode,seed,count):
    if mode not in ("days","rooms") or not 1<=count<=2048:
        raise ValueError("bounded material")
    palette = DAYS if mode=="days" else ROOMS
    rows = [r for pair in episodes(palette,seed,count) for r in pair]
    permutation = list(range(len(rows)))
    Random(seed+9123).shuffle(permutation)
    exposed = [rows[index].disclose() for index in permutation]
    data = {k:json.dumps(x,ensure_ascii=False,separators=(",",":")).encode()
            for k,x in zip(("messages","questions"),zip(*exposed),strict=True)}
    plan = dict(program=digest(__file__),world=digest(crossed_scene.__file__),mode=mode,
                grade=digest(crossed_grade.__file__),training=digest(crossed_practice.__file__),
                seed=seed,count=count,files={k:sha256(x).hexdigest() for k,x in data.items()})
    return rows,sorted(permutation,key=lambda i:permutation[i]),data,plan


def run(args):
    size,overlap = exposure()
    if overlap or size!=4002:
        raise ValueError("speaker split failed")
    rows,order,data,plan = material(args.mode,args.seed,args.count)
    if not args.methods:
        args.folder.mkdir(mode=0o700)
        for key,body in data.items():
            (args.folder/(key+".json")).write_bytes(body)
        (args.folder/"seal.json").write_text(json.dumps(plan,indent=2))
        return plan
    if plan!=json.loads((args.folder/"seal.json").read_bytes()) or len(set(args.methods))!=len(args.methods):
        raise ValueError("unmatched replay")
    import torch
    torch.set_num_threads(1)
    origins,reports = {},{}
    for name in args.methods:
        origins[name],answer = crossed_grade.collect(args.folder,name,plan,order)
        for side,x in answer.items():
            reports[name if side=="actual" else name+"."+side] = x
    docs,explicit = crossed_grade.explicit(rows)
    reports["bm25"] = dict(source=docs)
    outcome,comparisons = crossed_grade.analyze(rows,reports,args.mode=="days",("namea","nameb"))
    return dict(plan=plan,training_names=size,overlap=overlap,explicit=explicit,records=origins,
                methods=outcome,compared=comparisons)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("mode",choices=["days","rooms"])
    p.add_argument("seed",type=int)
    p.add_argument("count",type=int)
    p.add_argument("--methods",nargs="+")
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
