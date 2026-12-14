"""Vary the speaker strings during practice, retaining all other evidence.

Only the practice renderer knows which tokens were names. No lists, tags,
pronoun rules or segmentation instructions go to the deployed model.
"""
from dataclasses import replace
from random import Random
import re

from .encounters import PARTIES


FAMILY = "赵钱孙周郑褚卫冯蒋沈韩杨朱秦尤许何吕施孔曹严华金魏陶姜戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗方任袁柳唐罗薛雷贺倪汤滕殷毕郝安常傅齐康伍余顾孟黄萧尹姚汪毛狄戴宋董梁杜"
GIVEN = "艺蓉婧阳燕瑞平然海清香宏宇欣雯沐安晗雪玥沛航涵江萍璇晓劲宁春林晨云秋夏方新玲勇峰卓明琳婉珊桐岩嘉越柏遥诚凯文依楷钧乔川敏彤晶倩可青程安博佳星宁涵凌慧丰旭锦源丽娜恒思远"
TITLES = ("工","姐","哥","叔","姨","教授","同学","经理","师傅","老师","医生","师兄","师姐")
ALIAS = ("橘子","冰糖","柚子","薄荷","大白","蘑菇","木棉","冬瓜","布丁","西瓜","圆子","白鸽",
         "苏打","桃子","晨光","饼干","栗子","柠檬","奶茶","海风","可乐","小石头","玉米","橙子")


def one(rng):
    surname = rng.choice(FAMILY)
    a,b = rng.choice(GIVEN),rng.choice(GIVEN)
    return rng.choice([surname+a,surname+a+b,a+b,a+a,rng.choice(["小","老","阿"])+surname,
                       rng.choice(["小","阿"])+a,surname+rng.choice(TITLES),rng.choice(ALIAS)])


def renaming(groups,seed):
    people = PARTIES["fit"]
    names = re.compile("|".join(map(re.escape,people)))
    rng = Random(seed)
    for pair in groups:
        first = pair[0]
        observed = [t for t,_ in first.observations]
        participants = sorted(set(names.findall(" ".join(observed))))
        if len(participants)!=2:
            raise ValueError("the practice pairs must identify exactly two authors")
        mapping = {}
        for p in participants:
            value = one(rng)
            while value in mapping.values() or value in people:
                value = one(rng)
            mapping[p] = value

        def swap(row):
            def change(text):
                return names.sub(lambda m:mapping[m.group()],text)
            return replace(row,observations=tuple((change(t),dt) for t,dt in row.observations),
                           questions=tuple(change(q) for q in row.questions))
        yield tuple(swap(row) for row in pair)
