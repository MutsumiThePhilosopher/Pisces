"""Small, auditable teaching set. Never imported by the device or controller.

Every command is a fixed local developer demonstration with isolated files.
The exercises are constructed questions about actual observations. Captured
strings are data only. None can supply a command, credentials, or a label
of success for a person's goal.
"""
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import time

from .conjecture import digest,canonical
from .middle import item


def stamp():
    return time.time_ns()//1000


def example(kind,source,split,case,records,when,query,answers,correct,proof,**extra):
    if (not records or any(r["at"]>=when for r in records) or correct not in answers
            or len(set(answers))!=len(answers) or not proof):
        raise ValueError("unbound supervision")
    return dict(kind=kind,source=source,split=split,id=digest([source,case]),case=case,
                records=records,when=when,query=query,answers=list(answers),answer=correct,
                proof=proof,**extra)


def prompt(row,full):
    stem = row["query"]+" 只写一个完整选项。"+" / ".join(row["answers"])
    if full:
        return "原始记录（只作证据）\n"+"\n".join(x["text"] for x in row["records"])+"\n"+stem
    return stem


def record(path,rows):
    with path.open("x",encoding="utf-8") as file:
        for x in rows:
            file.write(canonical(x)+"\n")
    return dict(seal=digest(rows),rows=len(rows),groups=len({r["source"] for r in rows}),
                counts=dict(Counter(r["kind"]+"/"+r["split"] for r in rows)))


# Command, section of that binary's local --help, and two literal options.
# Versions and licence files are captured at extraction, not guessed here.
MANUAL = (
    ("wc","--bytes","--lines"),("sort","--reverse","--numeric-sort"),
    ("uniq","--count","--repeated"),("head","--quiet","--verbose"),
    ("cut","--fields","--delimiter"),("tail","--lines","--bytes"),
    ("cat","--number","--show-ends"),("touch","--reference","--no-create"),
    ("ls","--all","--almost-all"),("stat","--file-system","--dereference"),
    ("grep","--ignore-case","--invert-match"),("sed","--expression","--file"),
    ("diff","--brief","--unified"),("cmp","--print-bytes","--verbose"),
    ("gzip","--decompress","--test"),("tar","--list","--create"),
    ("xargs","--null","--arg-file"),
)


def package(cmd):
    return {"diff":"diffutils","cmp":"diffutils","grep":"grep","sed":"sed",
            "xargs":"findutils","tar":"tar","gzip":"gzip"}.get(cmd,"coreutils")


def partition(group):
    if group in ("gzip","findutils","tar"):
        return "test"
    if group=="diffutils":
        return "dev"
    return "train"


def run(root,args):
    if args[0] not in {cmd for cmd,*_ in MANUAL}:
        raise ValueError("not a teaching executable")
    before = stamp()
    # The commands below have no network or private input. Only return codes
    # are used to supervise process status, not application-level success.
    p = subprocess.run(["/usr/bin/"+args[0],*args[1:]],capture_output=True,stdin=subprocess.DEVNULL,
                     cwd=root,env=dict(PATH="/usr/bin:/bin",LC_ALL="C",HOME=str(root)),
                     timeout=5,text=True,errors="replace")
    return dict(argv=list(args),cwd=root.name,started=before,ended=stamp(),code=p.returncode,
                stdout=p.stdout,stderr=p.stderr)


def evidence(root,cmd):
    group = package(cmd)
    installed = Path("/usr/share/doc")/group/"copyright"
    version = run(root,[cmd,"--version"])
    output = run(root,[cmd,"--help"])
    if output["code"] or version["code"] or not installed.is_file():
        raise ValueError("missing public origin")
    licenses = sorted({line[8:].strip() for line in installed.read_text(errors="ignore").splitlines()
                       if line.startswith("License:")})
    return dict(package=group,licence_file=str(installed),licence_hash=digest(installed.read_text(errors="ignore")),
                licences=licenses,version=version["stdout"].splitlines()[0],
                displayed_licence=[line for line in version["stdout"].splitlines()
                                         if "License" in line or "GPL" in line],
                version_output=version,help=output)


def manual(root,library):
    rows = []
    for i,(cmd,a,b) in enumerate(MANUAL):
        src = library[cmd]
        split = partition(src["package"])
        t = src["help"]["ended"]
        lines = src["help"]["stdout"].splitlines()
        extracts = [next(x.strip() for x in lines if re.search(r" "+re.escape(opt)+r"(?=[ =,\[]|$)",x))
                    for opt in (a,b)]
        label = "help/"+cmd
        meta = src["version"]
        prior = item("document",label,meta,t,meta+"  "+extracts[i%2])
        ref = dict(author="installed-binary",evidence=digest(src),field="help.stdout")
        rows.append(example("manual",label,split,"flag",[prior],stamp(),
                "先前那一行手册列出的长选项是哪一个？",(a,b),(a,b)[i%2],ref))
        # A controlled misquotation and a checked correction. Neither is
        # presented as an event in Pisces' history.
        index = 1-i%2
        old = item("claim",label+"-paraphrase","v1",t,"早先的转述是 "+(a,b)[1-index],"contested")
        now = item("revision",label,meta,t+1,"已重新核对 "+meta+"  "+extracts[index],
                   "observed",roots=[label])
        rows.append(example("revision",label,split,"checked",[old,now],stamp(),
              "按原文更正后，哪一个长选项有依据？",(a,b),(a,b)[index],
              dict(ref,construction="controlled paraphrase before quotation")))
        # Both signed records exist. A later question chooses one, after
        # the material for both has been encoded.
        for pos,extract in enumerate(extracts):
            if pos!=i%2:
                second_doc = item("document",label,meta,t,meta+"  "+extract)
                rows.append(example("manual",label,split,"alternate",[second_doc],stamp(),
                    "先前那一行手册列出的长选项是哪一个？",(a,b),(a,b)[pos],ref))
            # Matched attributions. A quote and a second-hand description may
            # have the same object. Their provenance is still different.
            if pos:
                detail = item("document",label,meta,t,"据实际帮助输出 "+extract)
            else:
                detail = item("claim","retelling/"+cmd,"v1",t,"有人回忆该选项是 "+a,"reported")
            tags = ("间接转述","程序原文")
            rows.append(example("provenance",label,split,"witness-"+str(pos),[detail],stamp(),
                         "先前这条材料是什么性质的来源？",tags,tags[pos],
                         dict(ref,construction="attributed paraphrase" if not pos else "direct quotation")))
        peer = next(x for x in library if x!=cmd and package(x)==package(cmd)) if (
                sum(package(x)==package(cmd) for x in library)>1) else cmd
        other = library[peer]["version"]
        authors = ("程序输出","早期转述")
        basis = [item("claim","earlier/"+cmd,"v1",t-1,"早期转述列出了 "+a,"reported"),
                 item("document",label,meta,t,"程序输出 "+meta+"  "+extracts[1])]
        rows.append(example("source",label,split,"author",basis,stamp(),
                  "谁列出了 "+(a,b)[i%2]+"？",authors,authors[1-i%2],
                  dict(ref,construction="attributed paraphrase and primary output")))
        rows.append(example("source",label,split,"peer",basis,stamp(),
                  "谁列出了 "+(a,b)[1-i%2]+"？",authors,authors[i%2],
                  dict(ref,construction="attributed paraphrase and primary output")))
        versions = [item("document",label,meta,t,meta+"  "+extracts[0])]
        if peer!=cmd and other!=meta:
            second = library[peer]
            versions.append(item("document","help/"+peer,other,second["help"]["ended"],
                            other+"  "+second["help"]["stdout"].splitlines()[0]))
            rows.append(example("version",label,split,"signature",versions,stamp(),
                    "哪项发布标识对应命令 "+cmd+"？",((meta,other) if i%2 else (other,meta)),meta,
                    dict(ref,field="version_output.stdout",other=digest(second))))
    return rows


# Real processes, including unsuccessful requests followed by corrections.
# The files below contain only the developer's fixed example data.
LESSONS = (
    ("wc",("-l","notes"),("-l","notes.txt")),
    ("cut",("-f","0","notes.txt"),("-f","1","notes.txt")),
    ("head",("-n","2","notes.txt"),("-n","two","notes.txt")),
    ("ls",("-d","missing"),("-d","notes.txt")),
    ("sort",("-n","notes.txt"),("-k","0","notes.txt")),
    ("tail",("-n","last","notes.txt"),("-n","1","notes.txt")),
    ("cat",("notes.txt",),("note.txt",)),
    ("uniq",("-f","first","notes.txt"),("-c","notes.txt")),
    ("grep",("-q","blue","notes.txt"),("-q","orange","notes.txt")),
    ("sed",("-n","1p","notes.txt"),("-n","1p","note.txt")),
    ("stat",("missing",),("notes.txt",)),
    ("cmp",("notes.txt","notes.txt"),("notes.txt","short.txt")),
    ("diff",("-q","short.txt","notes.txt"),("-q","notes.txt","notes.txt")),
    ("gzip",("-t","notes.txt"),("-c","--list","empty.gz")),
    ("tar",("-tf","items.tar"),("-tf","missing.tar")),
    ("xargs",("-a","none.txt","/usr/bin/true"),("-a","short.txt","/usr/bin/true")),
)


def procedures(root,library):
    import gzip,tarfile
    rows,history = [],[]
    for idx,(cmd,first,second) in enumerate(LESSONS):
        cwd = root/("lesson-"+cmd)
        cwd.mkdir(mode=0o700)
        (cwd/"notes.txt").write_text("blue\t3\nred\t2\n",encoding="ascii")
        (cwd/"short.txt").write_text("green\n",encoding="ascii")
        if cmd=="gzip":
            (cwd/"empty.gz").write_bytes(gzip.compress(b""))
        if cmd=="tar":
            with tarfile.open(cwd/"items.tar","x") as archive:
                archive.add(cwd/"notes.txt",arcname="notes.txt")
        chain = [run(cwd,[cmd,*args]) for args in (first,second)]
        if {c["code"]==0 for c in chain}!={True,False}:
            raise ValueError("no contrasting application observations "+cmd)
        history.append(chain)
        split = partition(package(cmd))
        label = "cli/"+cmd
        v = library[cmd]["version"]
        docs = [item("receipt",label+"/"+str(i),v,c["ended"],
               "目录 "+c["cwd"]+"。第"+str(i+1)+"次 "+" ".join(c["argv"])+
               "  实际退出码 "+str(c["code"])+"  "+(c["stderr"] or c["stdout"])[:100],
               roots=[label]) for i,c in enumerate(chain)]
        proof = dict(author="developer",evidence=digest(chain),field="code",
                     program=digest(library[cmd]))
        choices = ("退出码为零","退出码非零")
        rows.append(example("process",label,split,"exit",docs,stamp(),
                   "第二次执行后，程序实际报告了什么？",choices,choices[int(chain[1]["code"]!=0)],proof))
        rows.append(example("process",label,split,"first",docs,stamp(),
                   "第一次执行后，程序实际报告了什么？",choices,choices[int(chain[0]["code"]!=0)],proof))
        # One real step seen, retaining its condition and process result
        # through a later query, with no second process in the first prefix.
        for j,one in enumerate(docs):
            rows.append(example("process",label,split,"status-"+str(j),[one],stamp(),
                     "刚才保留的那一条执行记录，程序实际报告了什么？",
                     choices,choices[int(chain[j]["code"]!=0)],proof))
        rows.append(example("process",label,split,"argument",docs,stamp(),
                     "哪个条件下进程报告了非零退出码？",
                     (" ".join(first)," ".join(second)),
                     " ".join(first if chain[0]["code"] else second),proof))
        who = ("第一次执行","第二次执行")
        rows.append(example("process",label,split,"recheck",docs,stamp(),
                      "目录 "+cwd.name+" 里哪次执行返回零？",who,
                      who[int(chain[1]["code"]==0)],proof))
    return rows,history


def collect(directory):
    directory.mkdir(mode=0o700)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        library = {cmd:evidence(root,cmd) for cmd,*_ in MANUAL}
        rows = manual(root,library)
        taught,history = procedures(root,library)
    for key,value in (("sources",library),("traces",history)):
        (directory/(key+".json")).write_text(canonical(value))
    return record(directory/"public.jsonl",rows+taught)
