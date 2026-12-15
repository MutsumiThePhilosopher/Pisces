"""A small expression language for fallible, named hypotheses.

A concept is invented by the proposer. Operands can refer to fields in the
current observation and constants visible in its work set. There are no
executable statements, calls to the world, or application vocabulary here.
"""
from dataclasses import dataclass
import ast
import json

from .basis import name
from .conjecture import canonical


GRAMMAR = """根据有限的实际反馈，提出两个有不同预测、且能解释已测记录的简洁假说。
每个假说必须给出一个自取的概念名称和一个判断本次操作能否成功的布尔表达式。
只使用以下 JSON 格式。["eq","列名","列名"] 比较同一行的两列是否相等。
["is","列名","观测值"] 检查一列是否等于一个常量。
["not",表达式] 否定。["and",表达式,表达式] 两项都成立。["or",表达式,表达式] 至少一项成立。允许嵌套。
选择下面未执行的操作之一做区分实验，尽量让两个表达式算出相反结果。
只答 JSON 数组 [[概念名,表达式],[概念名,表达式],操作编号]。概念名用双引号，操作编号为整数。"""


INFIX = """今天需要从几个正反实例归纳尚不确定的办理条件，并找出能证伪一种猜想的操作。
给两种互相竞争的解释。两种解释都在预测成功，每种都要与所有已测行的成功和失败完全一致。
给每个解释起名。用表头原名作变量，写出成功条件。可用 == 或 != 比较两列，或比较一列与带单引号的实际值。可用 and、or、not 和括号组合。
挑一个未测行的操作编号，使两种解释对它预测相反。只答三行，前两行各一个自取的名称、竖线符号和条件式，第三行只给一个操作编号整数。不要解释，不要写代码块。"""


def problem_text(problem,known,options,previous="",history="",syntax="array"):
    if not 1<=len(options)<=24 or len(known)>24:
        raise ValueError("bounded working set required")
    for row in options:
        if len(row)!=len(problem.fields) or not all(name(x) for x in row):
            raise ValueError("bad tool observation")
    header = problem.show(known)
    candidates = canonical([[i+1,*row] for i,row in enumerate(options)])
    if syntax not in ("array","infix"):
        raise ValueError("unsupported notation")
    parts = [GRAMMAR if syntax=="array" else INFIX]
    if syntax=="infix":
        parts.append("以下仅演示另一份表的答题格式，字段与实际问题无关。\n"
                     "轮廓判断|形状 == '圆' or 亮度 == '高'\n"
                     "记录来源|来源 != '旧表'\n2\n示例结束。现在请读实际记录。")
    if history:
        parts.extend(["参考经历，不能据此断定新制度相同。",history])
    parts.extend([header,"可检查的操作，首项是操作编号，后面依次是表头中的各列。",candidates])
    if previous:
        parts.extend(["上次提案的检查结果。请修订解释。",previous])
    text = "\n".join(parts)
    if len(text.encode())>5500:
        raise ValueError("narrow the working set")
    return text


@dataclass(frozen=True)
class Hypothesis:
    concept: str
    definition: tuple

    def result(self,problem,values):
        if len(values)!=len(problem.fields) or not all(name(x) for x in values):
            raise ValueError("expected a complete row")
        env = dict(zip(problem.fields,values,strict=True))
        def apply(tree):
            op,*args = tree
            if op=="eq":
                return env[args[0]]==env[args[1]]
            if op=="is":
                return env[args[0]]==args[1]
            if op=="not":
                return not apply(args[0])
            if op=="and":
                return apply(args[0]) and apply(args[1])
            if op=="or":
                return apply(args[0]) or apply(args[1])
            raise ValueError("unverified operator")
        return apply(self.definition)


def compile_expression(problem,seen,data):
    """Validate before evaluating, including any logically unreachable branch."""
    allowed = set(problem.fields)
    budget = 15
    def walk(node,depth):
        nonlocal budget
        budget -= 1
        if budget<0 or depth>5 or type(node)!=list or not node or type(node[0])!=str:
            raise ValueError("expression size or form")
        op,*args = node
        if op in ("is","eq"):
            if len(args)!=2 or not all(type(x)==str and x for x in args) or args[0] not in allowed:
                raise ValueError("invalid term or unknown field")
            if op=="eq" and args[1] not in allowed:
                raise ValueError("expected two fields")
            if op=="is" and not any(row[problem.fields.index(args[0])]==args[1] for row in seen):
                raise ValueError("literal was not observed in this field")
            return (op,*args)
        if op not in ("not","or","and") or len(args)!=(1 if op=="not" else 2):
            raise ValueError("unsupported operator or arity")
        return (op,*(walk(child,depth+1) for child in args))
    if type(data)!=list or len(data)!=2:
        raise ValueError("expected a named hypothesis")
    return Hypothesis(name(data[0]),walk(data[1],1))


def infix(text):
    """Translate a finite subset of expressions as data. No execution or name lookup."""
    def term(node):
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.Not):
            return ["not",term(node.operand)]
        if isinstance(node,ast.BoolOp) and isinstance(node.op,(ast.And,ast.Or)):
            op = "and" if isinstance(node.op,ast.And) else "or"
            first,*rest = [term(x) for x in node.values]
            for child in rest:
                first = [op,first,child]
            return first
        if (not isinstance(node,ast.Compare) or len(node.ops)!=1
                or not isinstance(node.ops[0],(ast.Eq,ast.NotEq)) or not isinstance(node.left,ast.Name)):
            raise ValueError("unsupported comparison")
        right, = node.comparators
        if isinstance(right,ast.Name):
            expr = ["eq",node.left.id,right.id]
        elif isinstance(right,ast.Constant) and type(right.value)==str:
            expr = ["is",node.left.id,right.value]
        else:
            raise ValueError("need a literal or a field")
        return ["not",expr] if isinstance(node.ops[0],ast.NotEq) else expr
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    if len(lines)!=3 or not lines[-1].isascii() or not lines[-1].isdecimal() or len(lines[-1])>2:
        raise ValueError("two named conditions and one experiment number required")
    result = []
    for line in lines[:2]:
        label,sep,expression = line.partition("|")
        if not sep:
            label,sep,expression = line.partition(":")
        if not sep:
            label,sep,expression = line.partition("：")
        if not sep or len(expression)>320:
            raise ValueError("a short condition after the separator required")
        try:
            tree = ast.parse(expression.strip(),mode="eval")
            result.append([name(label.strip()),term(tree.body)])
        except (SyntaxError,RecursionError) as exc:
            raise ValueError("unsupported expression") from exc
    return [*result,int(lines[-1])]


def parse(problem,known,options,response,syntax="array"):
    if type(response)!=str or len(response.encode())>3072:
        raise ValueError("bounded proposal required")
    if syntax=="infix":
        data = infix(response)
    elif syntax=="array":
        try:
            data = json.loads(response)
        except (ValueError,RecursionError) as exc:
            raise ValueError("invalid JSON") from exc
    else:
        raise ValueError("unsupported notation")
    if (type(data)!=list or len(data)!=3 or type(data[2])!=int or not 1<=data[2]<=len(options)):
        raise ValueError("two explanations and a proposed experiment required")
    seen = [row for row,_ in known]+list(options)
    first,second = [compile_expression(problem,seen,item) for item in data[:2]]
    if first.concept==second.concept:
        raise ValueError("need different references")
    return (first,second),data[2]-1


def examine(problem,known,options,response,syntax="array"):
    hypotheses,which = parse(problem,known,options,response,syntax)
    failures = [[i for i,(x,y) in enumerate(known) if h.result(problem,x)!=y] for h in hypotheses]
    futures = [[h.result(problem,row) for row in options] for h in hypotheses]
    distinct = [i for i,(a,b) in enumerate(zip(*futures,strict=True)) if a!=b]
    return dict(errors=failures,predictions=futures,differences=distinct,proposed=which,
                admissible=not any(failures) and which in distinct,
                concepts=[h.concept for h in hypotheses],definitions=[h.definition for h in hypotheses])


def critique(problem,known,options,response,syntax="array"):
    """Reject bad answers, never edit a suggestion or supply the hidden mechanism."""
    try:
        checked = examine(problem,known,options,response,syntax)
    except ValueError as error:
        if syntax=="infix":
            return dict(admissible=False,fault=str(error),message=(
                "未通过语法检查："+str(error)+"。请使用两行 名称|成功条件 和第三行的操作编号。"))
        return dict(admissible=False,fault=str(error),message=(
            "未通过语法检查："+str(error)+"。请严格输出三项：两个数组和一个整数。"
            '结构示意 [["假说甲",表达式甲],["假说乙",表达式乙],整数]。'
            "两条假说各自都要能判断成功，不能把失败的条件当成成功。"))
    messages = []
    for index,errors in enumerate(checked["errors"]):
        if errors:
            messages.append("假说%d与第%d次反馈不符。"%(index+1,errors[0]+1))
    if not checked["differences"]:
        messages.append("这两个假说对当前所有候选预测都一样。")
    elif checked["proposed"] not in checked["differences"]:
        messages.append("选择的实验不能区分这两个假说。")
    return dict(checked,message="".join(messages))
