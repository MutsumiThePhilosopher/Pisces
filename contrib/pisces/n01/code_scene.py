"""Examiner for an isolated direct-call rename in previously published modules.

Only this examiner and the offline training builder may parse source. The
reader receives anonymous entire files with no symbols or spans marked.
The executor's syntax tree is not an input to the memory or the choice.
"""
import argparse
import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory


def checksum(payload):
    return hashlib.sha256(payload).hexdigest()


def unique_id(text):
    return int(checksum(text.encode())[:12],16)


@dataclass(frozen=True)
class Task:
    helper: str
    options: tuple
    choice: int
    partner: int

    def visible(self):
        return [self.helper,*self.options]


def direct(source):
    module = ast.parse(source)
    defs = [f for f in module.body if isinstance(f,ast.FunctionDef)]
    count = Counter(f.name for f in ast.walk(module) if isinstance(f,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)))
    functions = {f.name:f for f in defs if count[f.name]==1 and f.name.isascii()}
    refs = defaultdict(set)
    calls = defaultdict(set)
    for node in ast.walk(module):
        if isinstance(node,ast.Name) and node.id in functions:
            refs[node.id].add(node)
    for name,f in functions.items():
        for node in ast.walk(f):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in functions:
                calls[name,node.func.id].add(node.func)
    links = {}
    for (owner,helper),entries in calls.items():
        if (owner!=helper and entries==refs[helper] and not any(
                isinstance(n,ast.arg) and n.arg==helper for n in ast.walk(functions[owner]))):
            links[helper] = owner
    return functions,links


def tasks(source,seed):
    definitions,links = direct(source)
    if len(definitions)<4 or not links:
        return []
    rng = Random(seed)
    by_owner = defaultdict(list)
    for helper,owner in links.items():
        by_owner[owner].append(helper)
    for values in by_owner.values():
        rng.shuffle(values)
    out = []
    while True:
        order = [name for name,items in by_owner.items() if items]
        rng.shuffle(order)
        order.sort(key=lambda k:-len(by_owner[k]))
        # A matched pair has two different callers, two helper questions
        # and exactly the same options. A preference for one caller cannot
        # answer both. Exclude the helper itself from both options.
        pair = next(((a,b,h,k) for a in order for b in order if a!=b
                     for h in by_owner[a] if h!=b for k in by_owner[b] if k!=a),None)
        if pair is None:
            break
        a,b,h,k = pair
        by_owner[a].remove(h)
        by_owner[b].remove(k)
        choices = tuple(rng.sample([a,b],2))
        pos = len(out)
        out.extend([Task(h,choices,choices.index(a),pos+1),Task(k,choices,choices.index(b),pos)])
    for owner,remaining in by_owner.items():
        for helper in remaining:
            alternative = rng.choice(sorted(set(definitions)-{helper,owner}))
            options = tuple(rng.sample([owner,alternative],2))
            out.append(Task(helper,options,options.index(owner),-1))
    return out


def apply_change(source,question,selection):
    """Rename the definition and inspect only the proposed caller for references."""
    if type(selection) is not int or selection not in (0,1):
        raise ValueError("one editable location")
    old = question.helper
    new = "_revised_"+old
    if new in source:
        raise ValueError("rename conflict")
    owner = question.options[selection]
    defs,_ = direct(source)
    lines = source.encode().splitlines(keepends=True)
    target = defs[old]
    header = lines[target.lineno-1]
    mark = header.index(old.encode(),target.col_offset+3)
    # Edit coordinates are relative to the pristine file. There is no
    # automatic fallback to another function if this one has no calls.
    changes = {(target.lineno-1,mark)}
    for node in ast.walk(defs[owner]):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id==old:
            changes.add((node.func.lineno-1,node.func.col_offset))
    for row,column in sorted(changes,reverse=True):
        line = lines[row]
        if line[column:column+len(old)]!=old.encode():
            raise ValueError("mismatched symbol span")
        lines[row] = line[:column]+new.encode()+line[column+len(old):]
    return b"".join(lines).decode(),new,len(changes)-1


def check(source,task,selection):
    rewritten,new,edits = apply_change(source,task,selection)
    with TemporaryDirectory() as folder:
        saved = Path(folder)/"candidate.py"
        saved.write_text(rewritten)
        payload = saved.read_text()
        compile(payload,"candidate.py","exec")
        # Independently compare the full modified AST against a global
        # module-local rename. Never execute arbitrary examined modules.
        target = ast.parse(source)
        for node in ast.walk(target):
            if isinstance(node,ast.FunctionDef) and node.name==task.helper:
                node.name = new
            elif isinstance(node,ast.Name) and node.id==task.helper:
                node.id = new
        verified = ast.dump(target)==ast.dump(ast.parse(payload))
    return verified,edits


def files(root,split,seed):
    if split not in ("fit","dev","test"):
        raise ValueError("unknown corpus")
    folder = root/"n01" if split=="test" else root
    for path in sorted(folder.glob("*.py")):
        if (path.is_symlink() or path.name.startswith("test_") or not 0<path.stat().st_size<=36000
                or split!="test" and (unique_id(path.stem)%5==0)!=(split=="dev")):
            continue
        data = path.read_text()
        questions = tasks(data,unique_id(data)+seed)
        if questions:
            yield data,questions


def prepare(root,split,seed,output):
    examples = list(files(root,split,seed))
    if not examples:
        raise ValueError("empty sample")
    Random(seed).shuffle(examples)
    contents = [s for s,_ in examples]
    reader = [[q.visible() for q in items] for _,items in examples]
    digest = {}
    output.mkdir(mode=0o700)
    for key,rows in (("text",contents),("after",reader)):
        source = json.dumps(rows,ensure_ascii=False,separators=(",",":")).encode()
        (output/(key+".json")).write_bytes(source)
        digest[key] = checksum(source)
    return dict(source=checksum(Path(__file__).read_bytes()),split=split,seed=seed,python=sys.version.split()[0],
                materials=digest,modules=len(examples),rename=sum(len(items) for _,items in examples),
                matched=sum(q.partner>=0 for _,items in examples for q in items)//2,
                input_bytes=sum(len(s.encode()) for s in contents))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("split",choices=("fit","dev","test"))
    cli.add_argument("output",type=Path)
    cli.add_argument("--seed",type=int,default=851201)
    args = cli.parse_args()
    print(json.dumps(prepare(args.root,args.split,args.seed,args.output),indent=2))
