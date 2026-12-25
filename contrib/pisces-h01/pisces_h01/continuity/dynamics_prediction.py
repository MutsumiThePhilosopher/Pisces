"""H02 adapter for *current* explicitly cited native H01 outcomes.

Rebuild bounded comparable samples from the single existing projection. This is
read-only, not another fact source; late revision removes/replaces old error.
"""
import json
from dataclasses import replace
from ..adapter import Adapter
from ..codec import hashed,Rejected
from ..runtime import reading
from ..store import References
from .dynamics import State,Observation,assimilate

PREDICTION_LIMIT=8
# Bound actual queries per current node, no corpus scan.
CITATION_LIMIT=32

def read_samples(j,nodes,profile):
    if not nodes:
        return tuple(nodes)
    with reading(j.control) as db:
        # Existing owner maintenance has already synchronized the index. Do
        # not run an independent prediction/evidence clock from this adapter.
        refs_view=References(Adapter(j.control),db)
        out=[]
        for n in nodes:
            w=j.get("workset",n.id)
            ids=list(dict.fromkeys(ref for a in reversed(w.data["artifacts"]) for ref in a["evidence"]))[:CITATION_LIMIT] if w else []
            samples=[]
            for pid in ids:
                row=db.execute("""SELECT p.*,o.id AS oid,o.status,o.reason,o.brier,o.actual,o.evidence,
                       o.sample_at,o.seq AS outcome_seq FROM predictions p JOIN decisions d ON d.prediction=p.id
                       JOIN outcomes o ON o.id=d.last_ref WHERE p.id=? AND p.branch=? AND d.status=o.status""",
                       (pid,j.control.root)).fetchone()
                if not row or row["status"] not in ("verified","contradicted") or row["reason"] not in ("observed","confirmed_absence") or row["actual"] is None or row["brier"] is None:
                    continue
                evidence=json.loads(row["evidence"])
                if not evidence:
                    continue
                # Native store verifies visibility/actualness; all references
                # used by the derived estimate belong to this same root.
                refs=(pid,row["oid"],*evidence)
                try:
                    if any(refs_view.ref(x)["branch"]!=j.control.root for x in refs): continue
                except Rejected:
                    continue
                labels=json.loads(row["outcomes"])
                error=row["brier"]/(1. if len(labels)==2 else 2.)
                if not 0<=error<=1:
                    continue
                target=json.loads(row["target"])
                # Instance IDs distinguish trials, not their forecast target.
                target.pop("instance",None)
                metric="binary_brier" if len(labels)==2 else "multiclass_brier_div2"
                signature=hashed((target,labels,row["coverage"],row["deadline"]-row["start"],
                                  row["conditions"],metric))
                samples.append((row["sample_at"],row["seq"],pid,row["oid"],error,signature,tuple(evidence)))
            # Latest comparable target; duplicates sharing a measurement
            # cannot manufacture additional apparent progress.
            samples.sort(reverse=True)
            seen=set(); chosen=[]
            if samples:
                target=samples[0][5]
                for x in samples:
                    if x[5]!=target or seen.intersection(x[6]):
                        continue
                    chosen.append(x);seen.update(x[6])
                    if len(chosen)>=PREDICTION_LIMIT: break
            base=replace(n,progress=None,uncertainty=None,target=None,error_short=None,
                         error_long=None,error_square_long=None,samples=0,prediction_refs=())
            local=State((base,))
            for i,x in enumerate(reversed(chosen),1):
                local=assimilate(local,(Observation(i,x[3],node=n.id,kind="prediction",
                                      error=x[4],target=x[5]),),profile)
            out.append(replace(local.nodes[0],last_ref=n.last_ref,prediction_refs=tuple(
                y for x in reversed(chosen) for y in (x[2],x[3]))))
        return tuple(out)


def current(j,refs):
    """Effect-free check of the same latest native adjudications, not a rescan."""
    if len(refs)%2 or len(refs)>2*PREDICTION_LIMIT:
        return False
    # This fence is also called *inside* execute._submit's native writer.
    # Reacquiring its exclusive lock there would deadlock on our own write.
    with reading(j.control) as db:
        for pid,oid in zip(refs[::2],refs[1::2]):
            row=db.execute("""SELECT d.last_ref,d.status FROM decisions d JOIN predictions p
                               ON p.id=d.prediction WHERE d.prediction=? AND p.branch=?""",
                               (pid,j.control.root)).fetchone()
            if not row or row["last_ref"]!=oid or row["status"] not in ("verified","contradicted"):
                return False
    return True
