#!/usr/bin/env python3
"""Offline discovery. Use only a local immutable tree, never an identity or a working HOME.

Emits locations and digests. Matches identify review surfaces, never decide which
words to remove. Run against the old tree as well as the reviewed snapshot.
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parents[3]
EXT="contrib/pisces-h01/"
AREA=("bin/","tools/","thinkers/","skills/","identities/",EXT)
SUPPORT=("audit","tests","evidence","migration","experiments","benchmarks","docs","reports")
SINKS=re.compile(r"""(?xi)
       prompt|instructions?|(?:^|[ _.-])system(?:$|[ _.-])|messages?|llm|usage|help
       |model[_ -]?(?:description|input)|\b(?:INTRO|SHARED|BOUNDARY|RULE|TOOLS|BASE)\b
       |recall|feedback|observation|context|response|orientation|description|scope=|detail=|purpose=""")
CUES=re.compile(r"""(?ix)
       \b(?:you|your|mine|i(?:'m)?|my|ours)\b|\b(?:always|never|only|prefer|choose|follow|example|avoid
       |must|should|no\ need|at\ most|one[-\ ]line|first\ person|concise|ambitious|empathetic
       |temperament|refusals?|holding\ message|goals?\ review|decide|ask|read|write|return|use)\b
       |(?:^|\W)FINAL(?:_FILE)?\b|NO_REPLY|DEFER:|\[\[next\]\]|(?:^|[^\w])MESSAGE(?:\s|$)
       |请|只允许|必须|不得|应该|示例|只能|禁止
""")
DOC=re.compile(r"""(?<!<)<<(?P<strip>-)?[ \t]*(?!<)(?P<q>["']?)(?P<tag>[A-Za-z_]\w*)(?P=q)""")
SHELL_FN=re.compile(r"^\s*(?:function\s+)?([a-zA-Z_][\w.-]*)\s*\(\s*\)\s*\{")
INCLUDE=re.compile(r"(?i)\{\{\s*[\w.]+\s*\}\}|(?:^|\s)(?:source|\.)\s+\S+|(?:\.md|\.tmpl)\b")
SENTENCE=re.compile(r"[a-zA-Z][a-zA-Z]+(?:[ ,.?!:/_-]+[a-zA-Z][a-zA-Z]+){2,}")


def sha(data):
    return hashlib.sha256(data if isinstance(data,bytes) else data.encode()).hexdigest()


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args])


def resolve(name):
    return git("rev-parse","--verify","--end-of-options",name+"^{commit}").decode().strip()


def role(path):
    parts=path.split("/")
    if any(p in SUPPORT or p in ("examples","design","terminal_bench2_eval") for p in parts):
        return "reference"
    if path==EXT+"README.md" or path==EXT+"meter/README.md" or path=="identities/README.md":
        return "reference"
    if path.startswith(EXT):
        return "extension"
    if path.startswith(AREA[:-1]):
        return "native"
    return "adjacent"


def sources(ref,whole=False):
    """Read blobs as data. Never follow symlinks or execute repository hooks."""
    args=["ls-tree","-r","-z",ref]
    if not whole:
        args.extend(["--",*AREA])
    rows=[]
    for record in git(*args).split(b"\0"):
        if not record:
            continue
        metadata,raw=record.split(b"\t",1)
        mode,kind,oid=metadata.split()
        if kind!=b"blob" or mode not in (b"100644",b"100755"):
            continue
        path=raw.decode()
        rows.append((path,oid))
    with subprocess.Popen(["git","-C",str(ROOT),"cat-file","--batch"],
                  stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        for path,oid in rows:
            proc.stdin.write(oid+b"\n")
            proc.stdin.flush()
            returned,kind,size=proc.stdout.readline().split()
            assert returned==oid and kind==b"blob"
            data=proc.stdout.read(int(size))
            assert len(data)==int(size) and proc.stdout.read(1)==b"\n"
            yield path,data
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError("git reader failed")


def literals(path,s):
    """Python AST covers adjacent literals, triple-quoted strings, f-strings,
    dictionaries, formatting expressions and descriptions within tool lists.
    Retain source span and parent scope even for a dynamic expression."""
    lines=s.splitlines()
    if path.endswith(".py") or ("python" in s.partition("\n")[0] and s.startswith("#!")):
        tree=ast.parse(s,filename=path)
        stack=[]
        def traverse(node,slot=""):
            scope=isinstance(node,(ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))
            if scope:
                stack.append(node.name)
            if isinstance(node,(ast.Assign,ast.AnnAssign,ast.AugAssign)):
                slot=lines[node.lineno-1].split("=")[0].strip()[:80]
            if isinstance(node,ast.Call):
                slot=ast.unparse(node.func)[:80]
            if isinstance(node,ast.keyword):
                slot=node.arg or slot
            if isinstance(node,ast.JoinedStr) or isinstance(node,ast.Constant) and isinstance(node.value,str):
                rendered=ast.unparse(node) if isinstance(node,ast.JoinedStr) else node.value
                yield node.lineno,node.end_lineno,"f-string" if isinstance(node,ast.JoinedStr) else "literal",\
                    ".".join([*stack,slot]).strip("."),rendered
            else:
                for child in ast.iter_child_nodes(node):
                    yield from traverse(child,slot)
            if scope:
                stack.pop()
        yield from traverse(tree)
    if path.endswith((".json",".jsonl")):
        def strings(o,slot):
            if type(o) is str:
                yield slot,o
            if type(o) is dict:
                for k,v in o.items():
                    yield from strings(v,slot+"."+k)
            if type(o) is list:
                for i,v in enumerate(o):
                    yield from strings(v,slot+f"[{i}]")
        documents=enumerate(lines,1) if path.endswith("jsonl") else [(1,s)]
        for num,doc in documents:
            try:
                obj=json.loads(doc)
            except ValueError:
                continue
            for key,val in strings(obj,"$"):
                yield num,num+len(doc.splitlines())-1,"json",key,val
    if path.endswith((".md",".tmpl",".txt")):
        yield 1,len(lines),"template",Path(path).name,s
    fn=""
    for i,line in enumerate(lines):
        if m:=SHELL_FN.match(line):
            fn=m[1]
        if INCLUDE.search(line):
            yield i+1,i+1,"include",fn,line
        for m in DOC.finditer(line):
            for n in range(i+1,len(lines)):
                if (lines[n].lstrip("\t") if m["strip"] else lines[n])==m["tag"]:
                    yield i+1,n+1,"heredoc",fn+"/"+m["tag"],"\n".join(lines[i+1:n])
                    break
        # Also capture shell assignments, adjacent interpolated pieces and
        # ignored parser branches. Text windows complement the AST.
        if SINKS.search(line) or CUES.search(line):
            yield i+1,i+1,"line",fn,line
    if not path.endswith((".md",".txt",".json",".jsonl",".py")):
        for m in re.finditer(r"""(?ms)^[ \t]*(?:(?:local|export)\s+)?(\w+)\s*\+?=(['"])(.*?)(?<!\\)\2[ \t]*$""",s):
            yield 1+s.count("\n",0,m.start()),1+s.count("\n",0,m.end()),"assignment",m[1],m[3]


def scan(ref,out,review=False):
    counts=collections.Counter()
    for path,src in sources(ref,True):
        area=role(path)
        if b"\x00" in src:
            counts[(area,"binary")]+=1
            continue
        try:
            s=src.decode()
        except UnicodeDecodeError:
            counts[(area,"non-utf8")]+=1
            continue
        counts[(area,"files")]+=1
        try:
            for a,b,kind,symbol,value in literals(path,s):
                if not value or not (kind in ("template","include","heredoc") or
                        SINKS.search(symbol+" "+value) or CUES.search(value)
                        or SENTENCE.search(value)):
                    continue
                item=dict(path=path,category=area,lines=[a,b],kind=kind,symbol=symbol,
                          digest=sha(value),chars=len(value))
                counts[(area,"candidates")]+=1
                if review:
                    item.update(sample=value.strip()[:180])
                out.write(json.dumps(item,ensure_ascii=False,sort_keys=True)+"\n")
        except (SyntaxError,ValueError) as e:
            counts[(area,"parser_failure")]+=1
            out.write(json.dumps(dict(path=path,error=type(e).__name__))+"\n")
    return {k:{why:n for (area,why),n in counts.items() if area==k}
            for k in sorted({area for area,_ in counts})}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("ref")
    cli.add_argument("out",type=Path)
    cli.add_argument("--review",action="store_true",help="include public source snippets in local output")
    opts=cli.parse_args()
    ref=resolve(opts.ref)
    with opts.out.open("x") as target:
        result=scan(ref,target,opts.review)
    print(json.dumps(dict(commit=ref,categories=result),sort_keys=True))
