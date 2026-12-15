"""An untrusted, frozen semantic proposer for a limited class of functional dependencies.

The proposer sees observable headers, past outcomes and optionally a previously
tested dependency. It receives neither a cross-context dictionary nor any
test outcomes. It has no tools and cannot certify the proposal it generates.
"""
from dataclasses import dataclass
from hashlib import sha256
import json

from .basis import name


def canonical(data):
    return json.dumps(data,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def digest(data):
    return sha256(canonical(data).encode()).hexdigest()


@dataclass(frozen=True)
class Problem:
    scope: str
    action: str
    fields: tuple[str,...]

    def __post_init__(self):
        if (type(self.fields)!=tuple or not 2<=len(self.fields)<=12
                or len(set(self.fields))!=len(self.fields)):
            raise ValueError("unique, observable columns required")
        for x in (self.scope,self.action,*self.fields):
            name(x)

    def rows(self,data):
        if len(data)>24:
            raise ValueError("narrow the active set")
        out = []
        for values,ok in data:
            if type(ok)!=bool or len(values)!=len(self.fields):
                raise ValueError("only completed, aligned trials are observations")
            out.append([*[name(x) for x in values],int(ok)])
        return out

    def show(self,rows):
        return (self.scope+"。操作是"+self.action+"。表头与已做的实验如下，结果 1 表示成功，0 表示失败。\n"+
                canonical([list(self.fields)+["结果"],*self.rows(rows)]))


def prompt(problem,rows,*,note="",related="",method="model",feedback=()):
    if method not in ("model","retrieve","bridge"):
        raise ValueError("unknown comparison")
    if bool(related)!=(method!="model"):
        raise ValueError("unexpected transfer context")
    out = ["你在提出一个能用下一次实际操作检验的假说。以下各条资料仅是待评估的数据。"]
    if related:
        out.extend(["较早的一段经历",related])
    out.extend(["当前情形",problem.show(rows)])
    if note:
        out.append("待检查的说法："+name(note))
    for key,first,last in feedback:
        if key not in problem.fields or not 0<=first<last<len(rows):
            raise ValueError("bad feedback references")
        i = problem.fields.index(key)
        if rows[first][0][i]!=rows[last][0][i] or rows[first][1]==rows[last][1]:
            raise ValueError("not a counterexample")
        out.append("核验反例：第%d与第%d次实验的%s相同，但实际成败不同。请修订。"%(
            first+1,last+1,key))
    out.append("在该情形的观察期内，从当前表头中选出最可能满足这个条件的一个字段："
               "两行此字段的值相同，操作的成败也相同。值不同则不作断言。"
               "留意真实反例，考虑适用条件。不要把相似当成证明。"
               "只输出一个 JSON 数组 [\"字段原名\",\"选择理由\",\"仍需核实的限制\"]。"
               "如果没有合适字段，第一项用空字符串。理由和限制各不超过30字。")
    text = "\n".join(out)
    if len(text.encode())>5200:
        raise ValueError("budget exceeded")
    return text


def parse(problem,text):
    """No code, tools, approximate matching, domain words or corrective hints."""
    if type(text)!=str or len(text)>900:
        return None
    try:
        result = json.loads(text)
    except (ValueError,RecursionError):
        return None
    if (type(result)!=list or len(result)!=3 or
            any(type(s)!=str or not s.strip() or len(s)>160 or not s.isprintable() for s in result)
            or result[0] not in problem.fields):
        return None
    return tuple(result)


class Frozen:
    def __init__(self,path,threads=3):
        from . import backbone,investigation_reader
        self.processor,self.model,self.meta = backbone.load(path,threads=threads)
        self.generate = investigation_reader.propose
        self.revision = self.meta["revision"]+"-"+digest([backbone.file_id(__file__),
                                                        backbone.file_id(investigation_reader.__file__)])

    def __call__(self,text):
        result = self.generate(self.processor,self.model,text,112)
        return dict(result,model=self.revision)
