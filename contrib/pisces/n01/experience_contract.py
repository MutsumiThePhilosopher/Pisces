"""Materialize eligible experience from the ONE audit log, never a simulator.

A counterfactual query is not the person's goal. Only the later reported
operation (or a turn ending without dispatch) supplies its target. The
teacher never sees the target in its early memory or supervises the meaning
of an application response, a personal text, or an unfinished proposal.
"""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sqlite3

from . import activities as a,experience_rows as rows
from .conjecture import digest,canonical
from .trajectory import materialize


def local_pair(batch):
    """Same observed state and action condition at fit and everyday write.

    Use the original measurement vectors at this prefix. A fitted posterior
    trained through a later event isn't an observation at an earlier time.
    The GRU which integrates these fields belongs to the trainable writer.
    """
    context = batch.source[-1].tolist()
    context.extend(batch.evidence[-1,:48-len(context)].tolist())
    action = batch.intervention[-1].tolist()
    if len(context)!=48 or len(action)!=48:
        raise ValueError("unrecognised occurrence or action layout")
    return [context,action]


def records(db,through):
    kinds = (a.ACTOR,a.INNER,a.REPORT,a.CONTROL,a.LANGUAGE,a.VERSION,
             "semantic-prediction/1","theory-graph/1","personal-revision/1","epistemic/1")
    sql = """SELECT seq,json_extract(body,'$.payload'),json_extract(body,'$.exhibit.source')
         FROM audit WHERE seq<=? AND kind='neural' AND json_extract(body,'$.operation')='intake'
         AND json_extract(body,'$.exhibit.source') IN ("""+",".join("?"*len(kinds))+") ORDER BY seq"
    for i,k,s in db.execute(sql,(through,*kinds)):
        e = json.loads(materialize(db,k))[1]
        if e["speaker"]!=s:
            raise ValueError("actor mismatch")
        yield (dict(seq=i,uid=e["uid"],who=s,at=e["happened"],blob=k),json.loads(e["content"]))


def once(d,k,v):
    if k in d:
        raise ValueError("ambiguous chain of custody")
    d[k] = v


def index(db,through):
    turns = defaultdict(dict)
    controls,receipts,corrections = defaultdict(dict),{},[]
    for name,x in records(db,through):
        s,k = name["who"],x.get("kind")
        pair = name,x
        if s==a.LANGUAGE:
            if k=="started":
                once(turns[name["uid"]],k,pair)
            elif k=="inference" and x["op"]=="plan":
                once(turns[x["turn"]],"plan",pair)
            elif k in ("working","end","intention"):
                once(turns[x["turn"]],k,pair)
        elif s==a.CONTROL and k in ("prepared","issued"):
            once(controls[x["proposal"]],k,pair)
        elif s in (a.ACTOR,a.INNER) and k in ("proposal","reflection"):
            once(turns[x["turn"]],"authored",pair)
        elif s==a.REPORT:
            once(receipts,x["order"],pair)
        elif s in ("theory-graph/1","personal-revision/1","epistemic/1"):
            corrections.append(dict(name,author=x.get("author") or x.get("provenance"),
                      revised=[cut["origin"] for cut in json.loads(materialize(db,name["blob"]))[1]["cuts"]]))
        elif s=="semantic-prediction/1":
            turn = x.get("when") or x.get("turn")
            if not isinstance(turn,str):
                raise ValueError("unidentified prediction")
            turns[turn].setdefault("forecast",[]).append(dict(name,issued=x["issued"],
                     parameters=x.get("parameters"),scene=x["scene"],request=x["tool"],
                     estimate=x["forecast"],model=x["release"]))
    return turns,controls,receipts,corrections


def qualification(turn,parts,controls,receipts):
    plan = parts.get("plan")
    w = parts.get("working")
    start = parts.get("started")
    end = parts.get("end")
    x = dict(turn=turn,chain={k:v[0] for k,v in parts.items() if k!="forecast"},
             input=w[1]["request"] if w else None,coverage=w[1].get("codes") if w else None,
             model=start[1]["model"] if start else None,author=plan[0]["who"] if plan else None,
             draft=plan[1].get("draft") if plan else None,forecasts=parts.get("forecast",[]),
             allowed="owner-local-only",application_target=False,goal_target=False,
             operator=None,dispatch=None,supervised=False,answer=None,
             private_segment=plan[1].get("reasoning") if plan else None,
             prior_visible=start[1].get("history") if start else None,
             issue=start[1].get("activity") if start else None,
             actual_input_version=start[1].get("version") if start else None,
             input_state=w[1].get("state") if w else None,
             assessor=plan[1].get("service",{}).get("revision") if plan and plan[1].get("service") else None)
    def exclude(why):
        return dict(x,exclude=why)
    if start and start[1].get("middle"):
        x.update(service_version=start[1]["middle"],provisional=plan[1].get("semantic_ref") if plan else None)
        if plan and not x["private_segment"]:
            return exclude("missing native binding")
    if not end:
        return exclude("open or interrupted")
    x["end"] = end[1]["status"]
    if "intention" in parts:
        # This is affirmative evidence of a withheld draft, not of its outcome.
        x["dispatch"] = "unissued" if x["end"]=="unissued" else "ambiguous"
        return exclude("unissued intention")
    if "authored" not in parts or not start or not w or not plan:
        return exclude("no accepted observation or missing bound input")
    a0,q = parts["authored"]
    u = a0["uid"]
    request = q["request"]
    tool = request.get("tool")
    x.update(activity=q.get("activity"),references=q.get("refs"),author=a0["who"],
             request=digest(request),parameters=digest(request.get("args",{})),
             state_seq=a0["seq"],question_seq=a0["seq"]+1,source=u,tool=tool)
    if not (start[0]["seq"]<w[0]["seq"]<plan[0]["seq"]<a0["seq"]<end[0]["seq"]
            and q["source"]==x["model"] and w[1]["turn"]==turn):
        return exclude("version or ordering")
    if x.get("service_version") and (not x["provisional"] or
            q.get("read_version")!=x["service_version"] or q.get("semantic_ref")!=x["provisional"]):
        return exclude("changed or missing cumulative service")
    if a0["who"]==a.INNER:
        if tool or u in controls or u in receipts or x["end"]!="reflection":
            return exclude("ambiguous internal disposition")
        x.update(dispatch="not-dispatched",outcome="internal",target_seq=end[0]["seq"])
    else:
        chain = controls.get(u,{})
        x["chain"].update({k:v[0] for k,v in chain.items()})
        if "issued" not in chain or "prepared" not in chain:
            return exclude("no dispatch proof")
        p,prepare = chain["prepared"]
        j,issue = chain["issued"]
        if not (a0["seq"]<p["seq"]<j["seq"] and tool==issue["tool"]==prepare["tool"]
             and issue["id"]==q["planned"]==prepare["id"] and issue["args"]==prepare["args"]):
            return exclude("dispatch mismatch")
        if (issue["args"]!=q.get("effect_args",request.get("args")) or
                issue.get("scope")!=q["scope"] or issue["activity"]!=q["activity"]):
            return exclude("request or scope changed before issue")
        x.update(dispatch=issue["id"],operator=issue["owner"],issued=digest(issue["args"]),
                 forecast=issue.get("prospect"),premises=q.get("premises",[]))
        if u not in receipts:
            return exclude("missing result")
        r,data = receipts[u]
        x["chain"]["receipt"] = r
        if (data["effect"]!=issue["id"] or data["tool"]!=tool or j["seq"]>=r["seq"]):
            return exclude("unpaired receipt")
        if (x["forecast"] and (q.get("prediction",data.get("prediction"))!=digest(x["forecast"])
                or data.get("prediction")!=digest(x["forecast"]))):
            return exclude("unpaired prospective estimate")
        x.update(received_at=data["arrived"],began=data.get("actual_start"),ended=data.get("actual_end"),
                 full_result=data.get("full_result"),picture=data.get("picture"),
                 target_seq=r["seq"],device_status=data["status"],device=data["source"],
                 observed_by=data.get("attribution"),prefix=data.get("result",{}).get("sequence"))
        if data["status"] not in ("confirmed","failed"):
            return exclude("device result unknown")
        if tool not in ("look","mouse"):
            return exclude("outside chosen ability")
        x["outcome"] = "failure" if data["status"]=="failed" else tool
    if x["question_seq"]>=x["target_seq"]:
        return exclude("no intervening boundary")
    return x


LABELS = dict(internal="只更新内部记录",look="取景得到确认",mouse="鼠标输入得到确认",
              failure="执行器报告失败")


def description(request):
    tool = request.get("tool")
    keys = sorted(k for k in request if k not in ("args","refs","tool") and request[k])
    params = request.get("args",{})
    action = params.get("action") if tool=="mouse" else None
    if action not in ("move","click","double_click","scroll_up","scroll_down"):
        action = None
    return ("当时模型提交的字段 "+" ".join(keys[:8])+"。操作字段 "+
          (tool or "空")+("，"+action if action else "")+"。参数名 "+
          (" ".join(sorted(params)) or "空"))


def extract(db,trace,output,*,through,train_end,dev_end,max_train=24,max_eval=10):
    from .learning_material import item,example,record
    if through<trace.header["through"] or not 0<train_end<dev_end<trace.header["through"]:
        raise ValueError("invalid study frontiers")
    audit = db.execute("SELECT max(seq) FROM audit").fetchone()[0]
    if audit!=through:
        raise ValueError("not a frozen history")
    turns,controls,receipts,corrections = index(db,through)
    catalog = [qualification(k,parts,controls,receipts) for k,parts in turns.items()]
    for x in catalog:
        if x.get("service_version") and x.get("input") and x.get("private_segment"):
            from .native_memory import verify_segment
            request = json.loads(materialize(db,x["input"]))
            inference = turns[x["turn"]]["plan"][1]
            part = verify_segment(db,inference,request,x["input"])
            if part["model"]!=x["service_version"]:
                raise ValueError("unbound experience model")
            x.update(presented=part["presented"],episode=part["episode"],bank=part["bank"],
                     segment_stop=part["stop"],continuation=part["parent"])
    # Keep later reuse and revisions beside the eligibility record, never
    # inside the causal model input. A detached raw frame is not a witness.
    from .desktop_input import WIRE,receipt_ok
    from .operations import desktop_spec
    references = defaultdict(list)
    for x in catalog:
        if x.get("prefix"):
            issue = controls[x["source"]]["issued"][1]
            raw = json.loads(materialize(db,x["full_result"])) if x["full_result"] else None
            seq = raw["sequence"] if raw else x["prefix"]
            if issue.get("contract")!=WIRE:
                raise ValueError("missing sequence contract")
            result = receipt_ok(desktop_spec(issue),seq)
            if result!=("ok" if x["device_status"]=="confirmed" else x["device_status"]):
                x.update(exclude="ambiguous partial result")
            x["event_versions"] = [s["id"] for s in seq["events"]]
        for ref in x.get("references") or ():
            references[ref].append(x["chain"]["authored"])
    for x in catalog:
        roots = [meta["uid"] for meta in x["chain"].values()]
        last = x.get("target_seq") or max((meta["seq"] for meta in x["chain"].values()),default=0)
        x["later"] = [y for r in roots for y in references[r] if y["seq"]>last]
        x["revisions"] = [c["uid"] for c in corrections if
                          c["seq"]>last and not set(roots).isdisjoint(c["revised"])]
    sought = {x["state_seq"] for x in catalog if "outcome" in x}
    local = {}
    scene = None
    for event,batch in rows.stream(trace):
        if event.frame is not None:
            scene = event.frame.screen
        if event.seq in sought:
            local[event.seq] = event.uid,local_pair(batch),scene
    pool,used = defaultdict(list),set()
    for x in catalog:
        if "exclude" in x:
            continue
        j = x["state_seq"]
        last = x["target_seq"]
        if j not in local or local[j][0]!=x["source"] or last>trace.header["through"]:
            x["exclude"] = "no retained causal state"
            continue
        split = "train" if last<=train_end else "dev" if last<=dev_end else "test"
        if j<=train_end<last or j<=dev_end<last:
            x["exclude"] = "crossing partition"
            continue
        # The target is a real turn, not an image classification. Do not
        # count repeated image visits as independent witnesses.
        x["screen"] = local[j][-1]
        x["split"] = split
        pool[split,x["outcome"]].append(x)
    examples = []
    for (split,outcome),cases in pool.items():
        limit = max_train if split=="train" else max_eval
        distinct = {}
        for x in cases:
            working = x["chain"]["working"]
            key = x["screen"] or working["uid"]
            if key in distinct:
                x["exclude"] = "repeated scene in class"
            else:
                distinct[key] = x
        group = list(distinct.values())
        n = len(group)
        positions = {int((i+.5)*n/limit) for i in range(limit)} if n>limit else set(range(n))
        for pos,x in enumerate(group):
            if pos not in positions:
                x["exclude"] = "cohort balance"
                continue
            pair = x["turn"]
            if pair in used:
                raise ValueError("repeat turn")
            used.add(pair)
            x["supervised"] = True
            x["answer"] = LABELS[outcome]
            record0 = x["chain"]["authored"]
            stamp = record0["at"]
            task = turns[pair]["authored"][1]["request"]
            cause = item("action" if x["tool"] else "thought",x["source"],x["model"],stamp,
                         description(task),"proposed" if x["tool"] else "tentative",
                         roots=[x["chain"]["working"]["uid"]])
            # Only the later, physically linked disposition is a target.
            # No status, after-image or resulting state is a model input.
            proof = {k:x[k] for k in ("state_seq","target_seq","question_seq","supervised",
                     "dispatch","source","author","model","request","activity","chain","input")}
            examples.append(example("disposition",pair,split,"actual",[cause],stamp+1,
                  "从这个片段出发，随后本轮的执行记录属于哪一类？只涉及派发与回执，不判断目标。",
                  tuple(LABELS.values()),x["answer"],proof,local=local[x["state_seq"]][1]))
    examples.sort(key=lambda t:t["proof"]["state_seq"])
    output.mkdir(mode=0o700)
    summary = record(output/"personal.jsonl",examples)
    with (output/"eligibility.jsonl").open("x") as f:
        for x in catalog:
            f.write(canonical(x)+"\n")
    summary.update(train_through=train_end,dev_through=dev_end,history=through,
                  retained_through=trace.header["through"],catalog=digest(catalog),
                  corrections=corrections,turns=len(catalog),
                  reasons=dict(Counter(x["exclude"] for x in catalog if "exclude" in x)),
                  classes=dict(Counter(x["split"]+"/"+x["outcome"] for x in catalog if x["supervised"])),
                  activity_counts={part:len({x["activity"] for x in catalog
                       if x["supervised"] and x["split"]==part}) for part in ("train","dev","test")},
                  distinct_screens=len({x["screen"] for x in catalog if x["supervised"] and x["screen"]}))
    (output/"lineage.json").write_text(canonical(summary)+"\n")
    return summary


def study(database,trajectory,output,**bounds):
    """Only sealed, checkpointed snapshots. Never join a running controller."""
    from .actual_trace import Trace
    if any((database.parent/(database.name+s)).exists() and
           (database.parent/(database.name+s)).stat().st_size for s in ("-wal","-journal")):
        raise ValueError("snapshot has a live or non-checkpointed journal")
    db = sqlite3.connect(database.resolve().as_uri()+"?mode=ro&immutable=1",uri=True)
    try:
        db.execute("PRAGMA query_only=ON")
        return extract(db,Trace.read(trajectory),output,**bounds)
    finally:
        db.close()
