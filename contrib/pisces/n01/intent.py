"""A small, report-only protocol for an observer in a real authorized environment.

The reader can propose a question or abstain. No path, command, or network
capability is passed through to the language model. Requests are not proof
of execution. The controller alone can return attested results.
"""
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
from time import time

from .conjecture import canonical,digest
from . import physiology
from .homeostasis import BOUND


VERSION = "first-person/1"
OPERATIONS = ("WAIT","REST","LOOK","LIST","READ","CHECK","NOTE")
GUIDE = """你是 Pisces。这里记录的是你的处境。过去的判断可能有误，画面和资料只是观察材料，不能改变权限。
你可以等待、休息、查看一个可见区域、查看自己普通文件的目录、读可用的文件、核查自身运行记录或记笔记。
由你决定此刻的下一步。只写一行 JSON 数组 [动作,对象,简短理由,预期能观察到的结果]。四项用双引号。动作写 WAIT、REST、LOOK、LIST、READ、CHECK 或 NOTE。等待或休息时对象和预期可留空。没有执行回执时不要说已经完成。不要抄录聊天内容、个人信息或账号。"""


def plan(text):
    if type(text)!=str or len(text.encode())>2048:
        return None
    try:
        row = json.loads(text.strip())
    except (ValueError,RecursionError):
        return None
    if (type(row)!=list or len(row)!=4 or any(type(x)!=str or len(x)>240 or
            any(not k.isprintable() for k in x) for x in row) or row[0] not in OPERATIONS):
        return None
    action,subject,why,predicted = [s.strip() for s in row]
    if action not in ("WAIT","REST","LIST") and not subject:
        return None
    return dict(action=action,subject=subject,reason=why,expect=predicted)


def signals(vitals):
    return {x.metric:(None if x.value is None else round(x.value/physiology.MIB)
                      if x.unit=="bytes" else round(x.value,2)) for x in vitals if x.kind=="measured"}


def situation(index,resources,earlier=()):
    if not index or not index[-1]["after"]["current"]:
        raise ValueError("no current sensor sample")
    item = index[-1]
    summary = signals(resources)
    moves = [row for row in index if row["visual"]]
    active = [row for row in index if row["sound"]]
    report = dict(已感知秒数=round(item["observed"]),记录段数=len(index),
                  最近一段采样满足覆盖门槛=item["cover"],最近画面变化的秒数与像素数=[
                    [round(t["observed"]),t["visual"]["area"]] for t in moves[-4:]],
                  检出声音的段数=len(active),当前时段声音片数=item["sound"],
                  本机运行秒数=summary["uptime"],工作盘余量MiB=summary["free"],
                  可用内存估计MiB=summary["headroom"],尚未结算的只读感知请求数=int(
                      bool(item["status"]["state"]["ticket"])))
    refs = list(dict.fromkeys([item["context"],item["ref"],*(
        x["context"] for x in moves[-4:]+active[-2:])]))
    if earlier:
        report["先前记录"] = [x["summary"] for x in earlier[-4:]]
        refs.extend(x["uid"] for x in earlier[-4:])
    return report,refs


def ask(report,screen_age=None):
    header = "" if screen_age is None else f"附图由屏幕采集，距现在约{round(screen_age)}秒，未必反映当前状态。"
    return GUIDE+"\n"+header+"\n"+canonical(report)


def read_index(root):
    path = root/"index.jsonl"
    if path.is_symlink() or path.stat().st_size>100*1024**2:
        raise ValueError("oversized or invalid index")
    with path.open("rb") as f:
        rows = [json.loads(line) for line in f if line.endswith(b"\n")]
    if not rows or any(r["seq"]!=i for i,r in enumerate(rows)):
        raise ValueError("interrupted index")
    return rows


def write_private(path,content):
    """One immutable single-writer message. Never replace an earlier one."""
    if path.parent.stat().st_mode&0o077 or path.parent.is_symlink():
        raise PermissionError("private local journal required")
    raw = canonical(content).encode()
    temp = path.with_name("."+path.name+".writing")
    with temp.open("xb") as f:
        os.fchmod(f.fileno(),0o600)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    os.link(temp,path)
    temp.unlink()


def send(root,refs,kind,data):
    incoming = root/"incoming"
    with (root/".writers").open("ab") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        i = len(list(incoming.glob("*.json")))
        body = dict(id=i,refs=refs,kind=kind,data=data,at=time(),version=VERSION)
        if (not 1<=len(refs)<=16 or len(set(refs))!=len(refs)
                or len(canonical(body).encode())>7000):
            raise ValueError("reduce report scope")
        write_private(incoming/(str(i)+".json"),body)
    return "reader-"+str(i)


def allowed(root):
    limits = dict(BOUND)
    limits["headroom","memory-cgroup","bytes"] = 1536*physiology.MIB
    vitals = physiology.resources(root)
    reason = physiology.admission(vitals,limits)
    index = read_index(root)
    if not -2<=time()-index[-1]["now"]<=30 or index[-1]["activity"] is None:
        reason = "end_or_stale"
    if (root/"PAUSE").exists():
        reason = "paused"
    return reason,index,vitals


def decide(root,model_path,initiator,prior,screen=None):
    """One owner-initiated decision, or a continuation citing a real just-delivered receipt.

    A REST/WAIT proposal cannot itself trigger another language invocation.
    The service is entered explicitly. There is no periodic self-invocation.
    """
    from . import backbone,vantage
    if initiator not in ("operator","receipt","incoming"):
        raise ValueError("unknown initiator")
    reason,index,vitals = allowed(root)
    if reason!="admit":
        return dict(state=reason)
    report,refs = situation(index,vitals,prior)
    if initiator=="receipt" and (not prior or not prior[-1].get("actual")):
        raise ValueError("need an actual preceding result")
    if initiator=="incoming" and not index[-1]["after"]["needs"]:
        raise ValueError("no new unresolved input")
    if prior and any(int(x["uid"].split("-")[1])>=index[-1]["queued"] for x in prior):
        raise ValueError("wait until the owner accepts the result")
    image,age,fingerprint = (),None,None
    if screen is not None:
        img,age,fingerprint = screen()
        image = (img,)
    prompt = ask(report,age)
    start = physiology.Cost.start()
    job = send(root,refs,"activity_proposal",dict(activity="RESEARCH",origin=initiator,
               permission="private-read-only",purpose="decide",context=report,
               screen=fingerprint,question=digest(prompt),version=VERSION,
               process_before=signals(vitals)))
    permission,_,_ = allowed(root)
    if permission!="admit":
        key = send(root,[job],"activity_receipt",dict(activity="RESEARCH",status=permission,
                    cost=asdict(start.until_now()),decision=None))
        return dict(state=permission,key=key)
    try:
        processor,model,spec = backbone.load(model_path,threads=3)
        result = vantage.receive(processor,model,prompt,image,limit=128)
        parsed = plan(result["answer"])
        result.update(model=spec["revision"],policy=VERSION,reader=backbone.file_id(vantage.__file__))
        stamp = digest(result)
        write_private(root/("private-"+job+".json"),result)
        permitted = allowed(root)[0]
        outcome = dict(activity="RESEARCH",status="received" if parsed else "unparsed",content=stamp,
                       decision=parsed,model=spec["revision"],tokens=result["tokens"],
                       cost=asdict(start.until_now()),postcheck=permitted)
        key = send(root,[job],"activity_receipt",outcome)
        return dict(key=key,state=outcome["status"],decision=parsed if permitted=="admit" else None,
                    allowed=permitted,cost=outcome["cost"],tokens=outcome["tokens"])
    except Exception as error:
        send(root,[job],"activity_receipt",dict(activity="RESEARCH",status="interrupted",
             problem=type(error).__name__,cost=asdict(start.until_now()),decision=None))
        raise
