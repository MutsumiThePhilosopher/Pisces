"""Explicit synthetic-only SafeJournal demo and checkpoint-verified read-only replay."""
import argparse,json,tempfile
from pathlib import Path
from dataclasses import asdict
from .harness import demo,summarize
from .harness_safe import SafeJournal,Checkpoint

def safe_demo(root,name="journal.jsonl"):
    if not isinstance(name,str) or name in ("",".","..") or "/" in name or "\\" in name or len(name)>120:
        raise ValueError("simple journal filename required")
    path=Path(root)/name
    checkpoints=[]
    latest=[]
    def factory(path,create=False):
        writer=SafeJournal(path.parent,path.name,create=create)
        latest[:]=[writer]
        return writer
    def restart(writer,path):
        trusted=writer.checkpoint()
        writer.close()
        reopened=SafeJournal(path.parent,path.name,resume=True,checkpoint=trusted)
        checkpoints.append(asdict(trusted))
        latest[:]=[reopened]
        return reopened
    report=demo(path,journal_factory=factory,restart_writer=restart)
    # Last digest and count were captured at the end by the writing loop;
    # verify the closed log against those trusted in-process values.
    cp=latest[0].checkpoint()
    if cp!=Checkpoint(report["journal_records"],report["digest"]):raise ValueError("final writer checkpoint mismatch")
    with SafeJournal(root,name,checkpoint=cp) as reader:
        if summarize(reader)!=report:raise ValueError("read-only replay differs")
    return dict(report,checkpoint=asdict(cp),restart_checkpoints=checkpoints)

def replay(root,name,checkpoint):
    with SafeJournal(root,name,checkpoint=checkpoint) as reader:
        return dict(summarize(reader),checkpoint=asdict(reader.checkpoint()))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic",action="store_true",required=True)
    p.add_argument("operation",choices=("demo","replay"))
    p.add_argument("--root",help="existing private absolute directory, no symlinks")
    p.add_argument("--name",default="journal.jsonl")
    p.add_argument("--count",type=int)
    p.add_argument("--digest")
    a=p.parse_args()
    if a.operation=="demo":
        if a.count is not None or a.digest is not None:p.error("demo starts new journal only")
        root=a.root or tempfile.mkdtemp(prefix="care-safe-synthetic-")
        result=safe_demo(root,a.name)
    else:
        if a.root is None or a.count is None or a.digest is None:p.error("replay requires root and externally retained checkpoint count/digest")
        root=a.root;result=replay(root,a.name,Checkpoint(a.count,a.digest))
    print(json.dumps(dict(root=root,name=a.name,**result),indent=2,sort_keys=True))
if __name__=="__main__":main()
