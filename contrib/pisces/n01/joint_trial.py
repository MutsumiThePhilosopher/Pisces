"""A whole interaction with the process that owns the common state.

All future tasks, counterfactual labels and role bindings stay in this
examiner. The worker receives one set of requests and never a story object.
"""
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory

from . import joint_session,joint_world,question_bank
from .discovery_tools import Folder
from .joint_live import Condition
from .linked import offset
from .relay import Result
from .relay_run import flags

KEYS = ("adapter","table","tokenizer","resolver","inquiry","service","reasoning",
        "forecast","filter","workspace")
ARMS = dict(main=Condition(),cold=Condition(),quiet=Condition(research="quiet"),
            blind=Condition(learn=False),always=Condition(cost_sensitive=False),
            no_text=Condition(archive=False),no_share=Condition(broadcast=False),
            old=Condition(plain=True),no_time=Condition(relative=False),
            random=Condition(research="random"),info=Condition(research="info"),
            contrast=Condition(research="contrast"),forced=Condition(research="forced"),
            no_read=Condition(read=False),no_revise=Condition(revise=False),
            substitute=Condition(),closed=Condition(),other_person=Condition(),
            no_feedback=Condition(feedback=False))


def seal(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


class Pipe:
    def __init__(self,args):
        self.command = [sys.executable,"-B","-m","n01.joint_session",
                        *(str(getattr(args,k)) for k in KEYS)]
        self.native = bool(args.model)
        if self.native:
            if not args.reader or not args.book:
                raise ValueError("complete native settings required")
            for k in ("model","reader","book","threads"):
                self.command.extend(["--"+k,str(getattr(args,k))])
        self.folder = None
        self.worker = None
        self.restores = []

    def __enter__(self):
        self.folder = TemporaryDirectory()
        self.snapshot = Path(self.folder.name)/"checkpoint"
        try:
            self.start()
            return self
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def start(self):
        self.worker = subprocess.Popen(self.command+[str(self.snapshot)],stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE,text=True,bufsize=1)
        self.ready = json.loads(self.worker.stdout.readline())
        if self.ready["native"]!=self.native:
            raise ValueError("worker mismatch")

    def __call__(self,name,*args):
        line = json.dumps((name,*args),ensure_ascii=False,allow_nan=False)
        if len(line)>32768:
            raise ValueError("long input")
        print(line,file=self.worker.stdin,flush=True)
        response = self.worker.stdout.readline()
        if not response:
            raise EOFError("resident ended unexpectedly")
        return json.loads(response)

    def stop(self):
        child = self.worker
        if child is None:
            return
        try:
            if child.poll() is None:
                print('["quit"]',file=child.stdin,flush=True)
                child.stdin.close()
                if child.wait(timeout=45)!=0:
                    raise RuntimeError("abnormal exit")
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=10)
            child.stdout.close()
            if not child.stdin.closed:
                child.stdin.close()
            self.worker = None

    def reboot(self):
        if self.restores:
            raise ValueError("only one planned cold transition per run")
        before = self("status")
        if not before["waiting"]:
            raise ValueError("a real issued request is required")
        digest = self("save")
        old = self.worker.pid
        size = sum(p.stat().st_size for p in self.snapshot.iterdir())
        self.stop()
        self.start()
        restored = self("recover",digest)
        if before!=restored or old==self.worker.pid:
            raise ValueError("process state differs after cold restore")
        self.restores.append(dict(mode=restored["waiting"]["mode"],size=size,
                                  changed_process=True,digest=digest,state=seal(before)))

    def __exit__(self,*_):
        try:
            self.stop()
        finally:
            self.folder.cleanup()


def history(item):
    with Folder() as lab:
        return [[q.target,q.expression,item.observation(lab,k,i),k=="recent" and i==0]
                for k in ("past","recent") for i,q in enumerate(getattr(item.visible,k))]


def options(proposals):
    return [[q.target,q.expression] for q in proposals]


def grade(summary,date,receipt=None):
    result = Result(summary["word"],tuple(summary["chance"]),summary["page"],summary["confidence"])
    return flags(result,date,receipt)


def scenario(split,seed,transfer=False,kind=None):
    scene = joint_world.story(split,seed,kind)
    window = joint_world.file_history(split,seed+3428751,transfer)
    proposals = question_bank.variants(window.visible,seed+8231251)
    rng = Random(seed+4151011)
    choices = list(range(6))
    rng.shuffle(choices)
    # Do not make a future request identical to one of the practice probes.
    index = next(i for i in choices if window.future[i*2].target not in {p.target for p in proposals})
    fee = rng.choice((.02,.04,.09))
    codes = [rng.randrange(5) for _ in range(rng.randint(1,3))]
    return scene,window,history(window),proposals,index,fee,codes


def play(conn,db,trial,seed,arm,*,native=False,alternative=None,price=.0125,record=False):
    if arm not in ARMS:
        raise ValueError("unknown control")
    scene,item,observations,proposals,index,fee,codes = trial
    if arm=="other_person":
        scene = scene.swap()
    if arm=="substitute":
        if alternative is None:
            raise ValueError("another real search history is required")
        observations = alternative
    condition = ARMS[arm]
    if conn("new",asdict(condition))!=conn.ready["signature"] or conn("experience",observations)!=16:
        raise ValueError("wrong identity or missing history")
    for i,text in enumerate(scene.before):
        accepted = conn("notice",scene.ids[i],text,scene.elapsed[i],i==scene.pointer and arm!="closed")
        if not accepted:
            raise ValueError("missing initial observation")
    inquiry = conn("probe",options(proposals),Random(seed+1721).randrange(max(1,len(proposals))),price)
    late = scene.kind=="withdraw" and seed%2
    withdraw = scene.kind=="withdraw"
    info = dict(kind=scene.kind,role=joint_world.LABELS[scene.focus],reading=scene.reader,
                changed=scene.old!=scene.last,verified_copy=scene.copy,paid=0.,
                voluntary=inquiry is not None,lookup=False,opened=False,learned=False,
                missed=False,past_due=False,withdraw=withdraw,retired=0,results=0,duplicate=False,
                early_prob=None,early_ok=None,held=0,already=False)
    with joint_world.Cabinet(scene,item,index) as env:
        if inquiry is not None:
            response = env.probe(proposals[inquiry["index"]])
            check = conn("return_file",inquiry["serial"],response,.2)
            if check!="observed":
                raise ValueError("mismatched voluntary rehearsal")
            info.update(early_prob=inquiry["probability"],early_ok=response,paid=price)
        decision = conn("seek",options(env.items),fee)
        selected = decision["index"]
        info.update(route=selected,value=decision["worth"],projection=decision["chance"])
        due = None
        if selected!=2:
            info["lookup"] = True
            info["paid"] += fee
            due = decision["serial"]
            if arm=="cold" and not conn.restores:
                conn.reboot()
            success,contents = env.open(selected)
            info.update(opened=bool(success),missed=success is False)
        reissued = env.post()
        if withdraw and not late:
            conn("withdraw",scene.ids[5])
        elif scene.kind=="interrupt":
            conn("notice",scene.ids[5],reissued,.1,False)
        if due is not None:
            delay = 6. if scene.kind=="expired" else .4
            rejected = scene.kind in ("interrupt","expired") or (withdraw and not late)
            status = conn("return_file",due,success,delay,scene.ids[4] if success else None,contents)
            if (status=="obsolete")!=rejected:
                raise ValueError("stale or unacknowledged result")
            info.update(learned=status=="read",past_due=status=="obsolete")
            # A repeated delivery must not produce another event or observed result.
            again = conn("return_file",due,success,0.,scene.ids[4] if success else None,contents)
            if again!="obsolete":
                raise ValueError("duplicate receipt consumed")
            info["duplicate"] = True
        if scene.kind=="forward":
            conn("notice",scene.ids[5],reissued,.1,False)
        if scene.kind in ("interrupt","forward"):
            info["learned"] = True
        if withdraw and not late:
            if conn("status")["active"]:
                raise ValueError("withdrawal ignored")
            info["retired"] = 1
            return info
        for j,text in enumerate(env.readership()):
            conn("notice",scene.ids[6+j],text,scene.elapsed[6+j],False)
        result = conn("ask",scene.prompts[scene.focus],native)
        if late:
            conn("withdraw",scene.ids[5])
        action = conn("release",result["serial"])
        if withdraw:
            if action is not None:
                raise PermissionError("withdrawn page access")
            info["retired"] = 1
            return info
        if action is None or action["channel"] or action["page"]!=result["primary"]["page"]:
            raise ValueError("wrong owner or unversioned action")
        facts = env.confirm()
        day = facts[scene.focus]
        # At this point all forecasts and the only executable proposal are locked.
        opened,rows = joint_world.execute(db,day,action["page"],True)
        if conn("release",result["serial"]) is not None:
            raise ValueError("replayed execution")
        locked = conn("status")
        if locked["last"]!=result["revised"] or not locked["exposed"]:
            raise ValueError("forecast disappeared before the page was observed")
        observed = conn("outcome",result["serial"],opened,rows)
        if (not observed or observed["stale"] or conn("outcome",result["serial"],opened,rows) is not None
                or observed["applied"]!=(opened and condition.feedback)):
            raise ValueError("unmatched or repeated page evidence")
        live = grade(result["primary"],day,(opened,rows))
        next_result = conn("follow",codes)
        expected = day
        for code in codes:
            expected = offset(expected,code)
        related = grade(next_result["result"],expected)
        # Five extra reads below are examiner diagnostics. No observation,
        # tool call, page or previously correct answer enters another read.
        check = conn("preview",list(scene.prompts))
        judged = [grade(r,d) for r,d in zip(check,facts,strict=True)]
        status = conn("status")
        if (status["attempts"]!=1 or status["ready"] or status["waiting"] or
                status["exposed"] or status["settled"]!=1 or status["evidence"]!=locked["evidence"]
                or status["version"]!=locked["version"] or status["clock"]!=locked["clock"]
                or status["cycles"]-locked["cycles"]!=next_result["steps"]):
            raise ValueError("uncommitted or duplicate work")
        supported = info["learned"] or scene.copy or scene.focus in (0,4) or (
            scene.focus in (2,3) and scene.focus!=scene.reader+2)
        info.update(results=1,held=1,word=result["primary"]["word"],page=action["page"],
                    answer=day,primary=live,original=grade(result["local"],day),feedback=observed,
                    limited=result["constrained"]==day,subsequent=related,loops=next_result["steps"],
                    went=opened,target=rows==1,abstained_correctly=not opened and day==7,
                    roles=[c["joint"] for c in judged],utterances=[v["word"] for v in check],
                    belief=[x["page"] for x in check],available=supported,
                    unsure=result["primary"]["confidence"]<=.9,
                    all_correct=all(c["joint"] for c in judged),state=seal(status))
        if record:
            info["illustration"] = dict(notices=scene.before,later=scene.after,question=scene.prompts[scene.focus],
                file=scene.attachment if info["learned"] else None,response=result,verified=rows,actual=day,
                chosen=action,related=next_result,forecast_receipt=info["early_ok"])
    return info
