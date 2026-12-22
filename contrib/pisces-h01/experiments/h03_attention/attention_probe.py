"""Offline H03-alpha.3 acceptance probe. No repo edits, network, or models."""
import argparse
import json
import subprocess
from pathlib import Path
import sys


def card(ident, kind, refs, priority, question=None, scope=("synthetic",), body=None):
    return dict(id=ident,kind=kind,refs=list(refs),priority=priority,scope=list(scope),
                question=question,body=body or ident)


def ids(pick):
    return sorted(c["id"] for group in pick["broadcasts"] for c in group["cards"])


def probes(select, fanout, lane, charge):
    results = {}
    known = {"r1","r2","r3","private-ref","recall-ref"}
    claim=card("observation","belief",["r1"],.93,"is the gate open?")
    alias=card("observation-copy","belief",["r1"],.89,"is the gate open?")
    contrary=card("counterexample","contradiction",["r2"],.56,"is the gate open?")
    supplement=card("optional-detail","forecast",["r3"],.1,"is the gate open?")

    def run(cards, slots, cap=10000, debt=None):
        return select({}, cards, trusted_refs=known, slots=slots, bytes_budget=cap, lane_age=debt)
    def row(name, observed, expected, why):
        results[name]=dict(observed=observed,expected=expected,pass_=observed==expected,why=why)
    p=run([claim,alias,contrary],2)
    row("independent_evidence_and_duplicate",ids(p),["counterexample","observation"],
        "Both independent sources fit; a duplicate summary gets no extra seat.")
    row("capacity_preserves_decisive_pair",ids(run([claim,contrary,supplement],2)),
        ["counterexample","observation"],
        "The assertion and its counterexample fit as a pair; optional detail can stay out.")
    p=run([claim,contrary],2,cap=charge([claim,contrary])-1)
    row("under_byte_cap_does_not_split_pair",ids(p),[],
        "The assertion and counterexample cannot fit together, so neither is selected alone.")

    private=card("private","recall",["private-ref"],.99,scope=("private",))
    p=run([claim,private],2)
    f=fanout(p,{"terra":["synthetic"],"flash":["synthetic"],"owner":["synthetic","private"]})
    signatures={who:sorted(c["id"] for group in groups for c in group["cards"])
                for who,groups in f.items()}
    row("identical_projection_with_scope_filter",signatures,
        dict(terra=["observation"],flash=["observation"],owner=["observation","private"]),
        "This is pure fanout of one decision, not proof that each provider consumed it.")

    recall=card("recall","recall",["recall-ref"],.01)
    debt={}
    winners=[]
    first=None
    for tick in range(16):
        fresh=card(f"signal-{tick}","perception",["r1"],.99)
        p=run([fresh,recall],1,debt=debt)
        winners.extend(ids(p))
        if "recall" in ids(p) and first is None:
            first=tick
        eligible,served=set(p["eligible"]),set(p["served"])
        debt={k:min(32,0 if k in served else debt.get(k,0)+1) for k in eligible}
    row("continuous_pressure_with_acknowledged_debt",first is not None and first<=4,True,
        "Assumes an acknowledged presentation each tick; does not claim a runtime timing bound.")
    results["continuous_pressure_with_acknowledged_debt"]["first_recall_tick_zero_based"]=first

    row("stale_source_cannot_compete",ids(select({}, [claim,contrary],
        trusted_refs={"r2"},slots=2,bytes_budget=10000)),["counterexample"],
        "Source authorization is a selector boundary; revision invalidation belongs upstream.")
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("checkout",type=Path)
    p.add_argument("--strict",action="store_true",help="return exit 1 for unmet alpha.3 targets")
    a=p.parse_args()
    checkout=a.checkout.resolve()
    sys.path.insert(0,str(checkout/"contrib"/"pisces-h01"))
    from pisces_h01.continuity.cognition_attention import select,fanout,lane,charge
    r=probes(select,fanout,lane,charge)
    sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=checkout,text=True).strip()
    tree=subprocess.check_output(["git","rev-parse","HEAD^{tree}"],cwd=checkout,text=True).strip()
    clean=not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],
                                        cwd=checkout,text=True).strip()
    if not clean:
        p.error("run against a checkout with no uncommitted tracked changes")
    output=dict(commit=sha,tree=tree,scope="selector/fanout only; synthetic; no native runtime or provider",
                passed=sum(x["pass_"] for x in r.values()),total=len(r),cases=r)
    print(json.dumps(output,ensure_ascii=False,indent=2))
    return int(a.strict and output["passed"] != output["total"])


if __name__=="__main__":
    raise SystemExit(main())
