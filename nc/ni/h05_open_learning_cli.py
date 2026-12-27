"""Exercise one numerical learning core on real, read-only GNU commands."""
import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import re
import resource
import subprocess
import tempfile
import time

import numpy as np

from h05_open_learning_core import (
    ACTIVE_CAP, EVENT_WIDTH, FEATURES, SLOTS, STATE_BYTES, WIDTH, frozen_arrays, load_core,
)
from ps06_particle_belief import digest, gz_write, save

ROOT = Path(__file__).resolve().parent
REG = ROOT/"PREREG/H05-Open-Learning-CLI-Pilot-v1.json"
CORE = ROOT/"h05_open_learning_core.py"
G35 = ROOT.parents[1]/"contrib/pisces-h01/experiments/h05/p01/closed/g35_v2"
ENV = {"LC_ALL":"C","LANG":"C","PATH":"/usr/bin:/bin"}
ENTRY = re.compile(r"^\s+(.*?)\s{2,}(\S.*)$")
FLAG = re.compile(r"--[a-z][a-z-]+")
STOP = frozenset("a an and as be by do for from in is it of on or per that the to use with when".split())
# Public task goals are sampled within disjoint practice and test schedules.
WORDING = {
    "sort-reverse": ("Put the lines in reverse alphabetical order.", "Order the lines from Z to A."),
    "sort-number": ("Sort the records by their numeric value.", "Place the numbers in ascending magnitude."),
    "sort-fold": ("Alphabetize the lines without regard to letter case.", "Put these lines in order, treating lower and upper case alike."),
    "sort-dedup": ("Sort and keep only unique lines.", "Alphabetize the input and retain one copy of each distinct line."),
    "uniq-duplicate": ("Print the repeated lines one for each adjacent group.", "Show one representative per run that occurs more than once."),
    "uniq-singleton": ("Print only unique lines that occur in groups of size one.", "Keep each line with no adjacent identical neighbor."),
    "uniq-fold": ("Merge adjacent lines ignoring differences in case.", "Keep the first of a run, treating lowercase and uppercase alike."),
    "uniq-count": ("Display the size of each adjacent group before its representative.",),
    "grep-fold": ("Print matching lines regardless of upper and lower case.",),
    "grep-invert": ("Keep only lines in which the search pattern is absent.",),
    "grep-line": ("Print only lines exactly equal to the search pattern.",),
    "grep-count": ("Return only how many lines include the pattern.",),
    "wc-lines": ("Return the number of newline-terminated records.",),
    "wc-words": ("Return the number of whitespace-separated tokens.",),
    "wc-bytes": ("Return the input size measured in bytes.",),
    "wc-width": ("Return the width of the longest input line.",),
}


def config():
    return json.loads(REG.read_text())


def program(app):
    return Path("/usr/bin")/app


def call(argv, incoming, scratch):
    result = subprocess.run(argv, input=incoming, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=ENV | {"TMPDIR":str(scratch)}, cwd=scratch, timeout=3, check=False)
    if len(result.stdout)+len(result.stderr) > 16000:
        raise ValueError("bounded program output exceeded")
    return dict(status=result.returncode,stdout=result.stdout.decode("ascii",errors="backslashreplace"),
                stderr=result.stderr.decode("ascii",errors="backslashreplace"))


def options(help_text):
    result = [("", "default behavior with no option")]
    for line in help_text.splitlines():
        entry = ENTRY.match(line)
        if entry is None:
            continue
        declarations,description = entry.groups()
        for flag in declarations.split(","):
            flag = flag.strip()
            if FLAG.fullmatch(flag) and flag not in ("--help","--version") and "random" not in flag.split("-"):
                if flag not in {f for f,_ in result}:
                    result.append((flag,description))
                break
    if not 1 < len(result) <= SLOTS:
        raise ValueError(f"public help option inventory out of capacity: {len(result)}")
    return result


def tokens(text):
    terms = re.findall("[a-z0-9]+",text.lower())
    return {t.removesuffix("s") if len(t)>4 else t for t in terms if t not in STOP}


def trigrams(terms):
    return {x[i:i+3] for x in terms for i in range(len(x)-2)}


def overlap(a,b):
    return len(a & b)/max(1,np.sqrt(len(a)*len(b)))


def token_hash(value):
    return int.from_bytes(sha256(value.encode()).digest()[:8],"little")


def features(goal, flag, explanation):
    g,d,f = map(tokens,(goal,explanation,flag))
    gg,dd = trigrams(g),trigrams(d | f)
    numeric = np.zeros(FEATURES,np.float32)
    term_sim,flag_sim,shape_sim = overlap(g,d),overlap(g,f),overlap(gg,dd)
    numeric[:4] = [1.,term_sim,flag_sim,shape_sim]
    for group,terms,weight in (("agree",g & (d | f),.45),("grams",gg & dd,.12),
                               ("goal",g,.13),("doc",d | f,.13)):
        for term in sorted(terms):
            tag = token_hash(group+"/"+term)
            numeric[4 + tag%(FEATURES-4)] += weight if tag & 256 else -weight
    score = 2.2*term_sim + 1.8*flag_sim + 1.1*shape_sim
    return numeric,score


def task(task_id, seed, test):
    rng = np.random.default_rng(seed)
    app, meaning = task_id.split("-")
    salt = "".join(rng.choice(list("vwxy"),size=4))
    lines = [salt+" ax","Alpha","alpha","alpha","alpha "+salt,"Beta","beta","Zeta","Zeta","xxalpha"]
    if app == "uniq":
        lines = [salt,"Alpha","alpha","alpha","Beta","beta","Zeta","Zeta","xxalpha"]
    elif meaning == "number":
        lines = [str(x) for x in rng.choice(np.arange(1,140),8,replace=False)]
    elif app in ("sort","wc"):
        lines = [lines[i] for i in rng.permutation(len(lines))]
    pattern = "alpha"
    incoming = "\n".join(lines)+"\n"
    phrasing = WORDING[task_id][int(test)] if len(WORDING[task_id]) == 2 else WORDING[task_id][0]
    return dict(task=task_id,app=app,prompt=phrasing,stdin=incoming,atoms=[pattern] if app=="grep" else [])


def expected(item):
    app, meaning = item["task"].split("-")
    lines = item["stdin"].splitlines()
    if app == "sort":
        result = {"reverse":lambda:sorted(lines,reverse=True),"number":lambda:sorted(lines,key=int),
                  "fold":lambda:sorted(lines,key=lambda v:(v.lower(),v)),"dedup":lambda:sorted(set(lines))}[meaning]()
    elif app == "uniq":
        key = str.lower if meaning == "fold" else None
        groups = [list(g) for _,g in groupby(lines,key)]
        result = {"duplicate":lambda:[g[0] for g in groups if len(g)>1],
                  "singleton":lambda:[g[0] for g in groups if len(g)==1],
                  "fold":lambda:[g[0] for g in groups],
                  "count":lambda:[f"{len(g):7d} {g[0]}" for g in groups]}[meaning]()
    elif app == "grep":
        pattern, = item["atoms"]
        result = {"fold":lambda:[line for line in lines if pattern in line.lower()],
                  "invert":lambda:[line for line in lines if pattern not in line],
                  "line":lambda:[line for line in lines if pattern == line],
                  "count":lambda:[str(sum(pattern in line for line in lines))]}[meaning]()
    else:
        result = [str({"lines":len(lines),"words":len(item["stdin"].split()),
                       "bytes":len(item["stdin"].encode()),"width":max(map(len,lines))}[meaning])]
    return "".join(line+"\n" for line in result)


def attempt(item, flag, scratch):
    argv = [str(program(item["app"])),*([flag] if flag else []),"--",*item["atoms"],*(["-"] if item["atoms"] else [])]
    receipt = call(argv,item["stdin"].encode(),scratch)
    return dict(flag=flag,receipt=receipt,success=receipt["status"]==0 and receipt["stdout"]==expected(item))


def positions(item, catalog):
    parsed = catalog[item["app"]]["options"]
    packet = np.zeros((SLOTS,FEATURES+2),np.float32)
    for i,(flag,description) in enumerate(parsed):
        packet[i,:FEATURES],packet[i,-2] = features(item["prompt"],flag,description)
        packet[i,-1] = 1.
    return parsed, packet


def numeric_event(row, success):
    event = row.copy()
    event[-1] = success
    return event


def literal_record(prompt,flag,explanation,success):
    record = np.zeros(256,np.uint8)
    for text,start,width in ((prompt,0,96),(flag,96,31),(explanation,127,128)):
        b = np.frombuffer(text.encode("ascii")[:width],np.uint8)
        record[start:start+len(b)] = b
    record[-1] = 2 if success else 1
    return record


class Controls:
    def __init__(self):
        self.literal = np.zeros((4,256),np.uint8)
        self.recent = np.zeros((128,2),np.float32)
        self.linear = np.zeros(FEATURES,np.float32)

    def feedback(self, item, choice, row, success):
        flag, description = choice
        self.literal[1:] = self.literal[:-1].copy()
        self.literal[0] = literal_record(item["prompt"],flag,description,success)
        idx = token_hash(flag)%len(self.recent)
        self.recent *= .92
        self.recent[idx] += (1,success)
        v = row[:FEATURES]
        logits = np.clip(v@self.linear+row[-2],-12,12)
        self.linear = (.996*self.linear+.43*(success-1/(1+np.exp(-logits)))*v).clip(-2,2).astype(np.float32)

    def score(self, mode, item, choices, packet):
        logits = packet[:len(choices),-2].astype(float)
        if mode == "linear":
            logits += packet[:len(choices),:FEATURES]@self.linear
        elif mode == "recent":
            for i,(flag,_) in enumerate(choices):
                total,correct = self.recent[token_hash(flag)%len(self.recent)]
                logits[i] += (2*correct-total)/(1+total)
        elif mode == "literal":
            scores = np.zeros(len(choices))
            normal = np.ones(len(choices))
            g = tokens(item["prompt"])
            for row in self.literal:
                if not row[-1]:
                    continue
                old_goal,old_flag,old_doc = (bytes(row[start:end]).split(b"\0",1)[0].decode("ascii")
                                             for start,end in ((0,96),(96,127),(127,255)))
                for i,(flag,doc) in enumerate(choices):
                    weight = overlap(g,tokens(old_goal)) * (float(flag==old_flag)+overlap(tokens(doc),tokens(old_doc)))
                    scores[i] += (1. if row[-1]==2 else -1.)*weight
                    normal[i] += weight
            logits += scores/normal
        return logits


def select(scores):
    return int(np.argmax(scores))


def fit_world(core, cfg, catalog, world, scratch, *, autonomous=False):
    state = core.initialize()
    controls = Controls()
    log = []
    early = None
    for t,ident in enumerate(cfg["training_tasks"]):
        item = task(ident,[cfg["rng_seed"],world,t,5],False)
        choices, packet = positions(item,catalog)
        rng = np.random.default_rng([cfg["rng_seed"],world,t,991])
        # A shared practice stream starts with the public lexical best and samples varied alternatives.
        fixed = [select(packet[:len(choices),-2])]
        remainder = sorted(set(range(len(choices)))-set(fixed))
        fixed.extend(map(int,rng.choice(remainder,size=cfg["rounds"]-1,replace=False)))
        available = packet.copy()
        for k in range(cfg["rounds"]):
            if autonomous:
                scored = core.readout(core.begin_query(state,available.ravel()))
                index = select(scored)
            else:
                index = fixed[k]
            receipt = attempt(item,choices[index][0],scratch)
            state = core.feedback(state,numeric_event(packet[index],receipt["success"]))
            controls.feedback(item,choices[index],packet[index],receipt["success"])
            log.append(dict(index=index,trial=k,item=item,**receipt))
            available[index,-1] = 0
        if t==2:
            early = core.checkpoint(state)
    return state,early,controls,log


def test(core, cfg, catalog, states, controls, world, scratch):
    for panel,tasks in cfg["panels"].items():
        for slot,ident in enumerate(tasks):
            item = task(ident,[cfg["rng_seed"],world,slot,token_hash(panel)%2**32,227],True)
            choices, original = positions(item,catalog)
            for arm in (*cfg["controls"],"autonomous"):
                packet = original.copy()
                moves = []
                for k in range(cfg["test_budget"]):
                    if arm in states:
                        scores = core.readout(core.begin_query(states[arm],packet.ravel()))[:len(choices)]
                    else:
                        scores = controls.score(arm,item,choices,packet)
                        scores[packet[:len(choices),-1]==0] = -32.
                    index = select(scores)
                    if not packet[index,-1]:
                        raise ValueError("readout picked an unavailable action")
                    result = attempt(item,choices[index][0],scratch)
                    moves.append(dict(index=index,scores=np.asarray(scores,np.float32).tolist(),**result))
                    if result["success"]:
                        break
                    packet[index,-1] = 0
                yield dict(world=world,panel=panel,item=item,arm=arm,moves=moves)


def catalogue(cfg, scratch):
    result = {}
    for app in cfg["software"]:
        receipt = call([str(program(app)),"--help"],b"",scratch)
        if receipt["status"] or receipt["stderr"]:
            raise ValueError("native public help failed")
        result[app] = dict(options=[list(x) for x in options(receipt["stdout"])],receipt=receipt,
                           executable_sha256=digest(program(app)))
    return result


def signature(cfg):
    paths = (REG,CORE,Path(__file__),ROOT/"verify_h05_open_learning_cli.py",
             ROOT/"ps06_particle_belief.py",ROOT/"ps06_particle_belief_core.py",
             *(G35/name for name in ("codec.py","harness.py","seal.py","worker.py")))
    return {str(p.relative_to(ROOT.parents[1])):digest(p) for p in paths}


def freeze(out):
    out.mkdir(parents=True)
    cfg = config()
    with tempfile.TemporaryDirectory(prefix="h05-cli-") as folder:
        save(out/"catalogue.json",catalogue(cfg,Path(folder)))
    np.savez(out/"slow.npz",**frozen_arrays())
    save(out/"freeze.json",dict(sources=signature(cfg),catalogue=digest(out/"catalogue.json"),
                                model=digest(out/"slow.npz")))
    save(out/"freeze-receipt.json",dict(sha=digest(out/"freeze.json"),locked_ns=time.time_ns()))


def locked(out):
    cfg = config()
    fixed = json.loads((out/"freeze.json").read_text())
    receipt = json.loads((out/"freeze-receipt.json").read_text())
    if (fixed != dict(sources=signature(cfg),catalogue=digest(out/"catalogue.json"),model=digest(out/"slow.npz"))
            or receipt["sha"] != digest(out/"freeze.json")):
        raise ValueError("model, sources or program catalogue changed")
    catalog = json.loads((out/"catalogue.json").read_text())
    if any(catalog[app]["executable_sha256"] != digest(program(app)) for app in cfg["software"]):
        raise ValueError("pinned native executable changed")
    return cfg,catalog,receipt


def witness(out,cfg,catalog,state,world):
    import sys
    sys.path.insert(0,str(G35))
    from harness import ResearchSession
    for panel in cfg["panels"]:
        ident = cfg["panels"][panel][0]
        worker = ResearchSession(core_path=CORE,model_path=out/"slow.npz",mode="N-closed",
                                 scope="h05_open_learning_cli",event_width=EVENT_WIDTH,query_width=WIDTH,
                                 classes=SLOTS,max_state_bytes=STATE_BYTES,max_active_bytes=ACTIVE_CAP).initialize()
        try:
            worker.prepare_closed()
            worker.state = worker.core.restore(state)
            worker.watermark = len(cfg["training_tasks"])*cfg["rounds"]
            worker.stage_closed_state()
            def reveal():
                item = task(ident,[cfg["rng_seed"],world,0,token_hash(panel)%2**32,227],True)
                return positions(item,catalog)[1].ravel()
            result = worker.finish_closed_readout(reveal)
            np.testing.assert_array_equal(result["result"]["logits"],worker.core.readout(worker.core.begin_query(state,reveal())))
            yield dict(panel=panel,world=world,trace=result)
        finally:
            worker.close()


def run(out):
    wall,cpu = time.monotonic(),time.process_time()
    cfg,catalog,opening = locked(out)
    started = time.time_ns()
    if started <= opening["locked_ns"]:
        raise ValueError("outcome preceded model freeze")
    core = load_core(out/"slow.npz")
    worlds, traces, evaluations = [], [], []
    with tempfile.TemporaryDirectory(prefix="h05-cli-") as folder:
        scratch = Path(folder)
        for w in range(cfg["worlds"]):
            trained,early,control,log = fit_world(core,cfg,catalog,w,scratch)
            exchanged,_,_,donor = fit_world(core,cfg,catalog,w+cfg["worlds"],scratch)
            autonomous,_,_,active = fit_world(core,cfg,catalog,w,scratch,autonomous=True)
            states = dict(history=trained,zero=core.initialize(),exchange=exchanged,frozen=early,autonomous=autonomous)
            worlds.append(dict(world=w,history=log,exchange=donor,autonomous=active,
                               states={a:{k:v.tolist() for k,v in state.items()} for a,state in states.items()}))
            if w==0:
                traces.extend(witness(out,cfg,catalog,trained,w))
            evaluations.extend(test(core,cfg,catalog,states,control,w,scratch))
    names = ("practice.jsonl.gz","evaluation.jsonl.gz","sealed.jsonl.gz")
    for name,data in zip(names,(worlds,evaluations,traces),strict=True):
        gz_write(out/name,data)
    write_lock = dict(started_ns=started,closed_ns=time.time_ns(),files={n:digest(out/n) for n in names})
    save(out/"evaluation-lock.json",write_lock)
    timing = resource.getrusage(resource.RUSAGE_CHILDREN)
    save(out/"resources.json",dict(wall_s=time.monotonic()-wall,cpu_s=time.process_time()-cpu,
                                  child_cpu_s=timing.ru_utime+timing.ru_stime,child_rss_kib=timing.ru_maxrss,
                                  gpu=False,external_models=0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","run"))
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    (freeze if args.phase == "freeze" else run)(args.out)
