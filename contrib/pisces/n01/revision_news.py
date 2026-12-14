"""Short follow-ups delivered in an already open activity. Evaluation labels never enter READ."""
from dataclasses import dataclass
from random import Random

from . import encounters


# The environment has its own calendar and its own human-facing notices.
# An unset date stays unset under a relative shift.
EARLIER_TWO,LAST,NEXT,LATER_TWO,STAY,UNSET = range(6)
DELTAS = (-2,-1,1,2,0,None)
COURSE = (
    ("提前两天。","这场活动往前挪两天。","新时间比刚才说的早两天。","现决定提前两天举行。","日程提前两日。","改到之前那天的前两天。"),
    ("提前一天。","这场活动往前挪一天。","新时间比刚才说的早一天。","现决定提前一天举行。","日程提前一日。","改到之前那天的前一天。"),
    ("推迟一天。","这场活动往后挪一天。","新时间比刚才说的晚一天。","现决定推迟一天举行。","日程延后一日。","改到之前那天的后一天。"),
    ("推迟两天。","这场活动往后挪两天。","新时间比刚才说的晚两天。","现决定推迟两天举行。","日程延后两日。","改到之前那天的后两天。"),
    ("时间不变。","这场活动还是照原来安排。","时间就按刚才说的。","现决定保持原来的安排。","日程照旧。","不改日期了。"),
    ("日期待定。","这场活动哪天举行还有待商量。","新时间还没决定。","原来的安排取消，另行通知。","日程暂时没定。","具体哪一天还不清楚。"),
)
PRACTICE = (
    ("通知一下，提前两天办。","活动调整到原来日期的前两天。"),
    ("通知一下，提前一天办。","活动调整到原来日期的前一天。"),
    ("通知一下，推迟一天办。","活动调整到原来日期的后一天。"),
    ("通知一下，推迟两天办。","活动调整到原来日期的后两天。"),
    ("通知一下，还是老时间。","活动日期保持不变。"),
    ("通知一下，日期未定。","活动时间有变，等我们确认后再说。"),
)
RESERVE = (
    ("跟大家确认下，咱们提前两天见。","比先前安排的早两天，其他不变。","请把时间往前调两日。"),
    ("跟大家确认下，咱们提前一天见。","比先前安排的早一天，其他不变。","请把时间往前调一日。"),
    ("跟大家确认下，咱们推迟一天见。","比先前安排的晚一天，其他不变。","请把时间往后调一日。"),
    ("跟大家确认下，咱们推迟两天见。","比先前安排的晚两天，其他不变。","请把时间往后调两日。"),
    ("跟大家确认下，咱们还是按原计划见。","先前安排的日期没变。","请保留原定时间。"),
    ("跟大家说一声，时间暂时定不下来。","先前的日期作废，什么时候办以后再说。","现在还不能确定活动日期。"),
)
SEED = 671381


def shifted(old,edit):
    offset = DELTAS[edit]
    return 7 if offset is None or old==7 else (old+offset)%7


def inventory(split):
    return {"fit":COURSE,"dev":PRACTICE,"test":RESERVE}[split]


def alphabet(split):
    rows = [s for group in inventory(split) for s in group]
    if len(set(rows))!=len(rows):
        raise ValueError("one meaning per utterance")
    return sorted(rows)


@dataclass(frozen=True)
class Edit:
    scene: object
    question: object
    kind: int
    text: str

    def previous(self):
        return self.scene.evidence(self.question)[1].day

    def truth(self):
        return shifted(self.previous(),self.kind)


def pairs(split,seed,count):
    if split not in ("dev","test") or (split=="test" and (seed,count)!=(SEED,96)):
        raise ValueError("unapproved evaluation")
    bank = inventory(split)
    rng = Random(seed)
    for i in range(count):
        # Holding evidence fixed, vary the notice. Holding the notice
        # fixed, vary a single old day. Same-course controls do neither
        # or preserve the answer despite a change.
        pattern = i%8
        expected_unknown = pattern==7
        while True:
            history = encounters.sample(split,rng)
            group = rng.choice(history.group_ids)
            q = encounters.request(split,group,1,rng.randrange(len(encounters.QUERIES[split][1])))
            old = history.evidence(q)[1]
            if (old.day==7)==expected_unknown:
                break
        base = i//8
        style = base%len(bank[0])
        other = history
        if pattern<3:
            name = "prior"
            left = right = (base+pattern)%4
            other = encounters.twin(split,history,q,rng)
            while other.evidence(q)[1].day==7:
                other = encounters.twin(split,history,q,rng)
        elif pattern<6:
            name = "notice"
            left,right = ((LAST,NEXT),(EARLIER_TWO,LATER_TWO),
                          (base%4,STAY if base%2==0 else UNSET))[pattern-3]
        elif pattern==6:
            name = "unchanged"
            left = right = STAY
            other = encounters.twin(split,history,encounters.request(split,group,2,0),rng)
        else:
            name = "unresolved"
            left,right = rng.sample(range(5),2)
        outcomes = (Edit(history,q,left,bank[left][style]),Edit(other,q,right,bank[right][style]))
        if (outcomes[0].truth()!=outcomes[1].truth())!=(pattern<6):
            raise ValueError("not a valid contrast")
        yield name,outcomes if rng.random()<.5 else outcomes[::-1]
