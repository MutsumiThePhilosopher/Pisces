"""Opaque typed benefit cases; evaluator separate from proposal implementation."""
from dataclasses import replace
import csv,json
from itertools import product
from pathlib import Path
import random,resource,sys,time,unittest

from ..care_c021.contracts import Case
from .action_choice import ActionFeedback
from .inferred_goal import ConsiderationGrant,InferredConcern,propose_inferred
from .contracts import Opportunity


SEEDS=(59,61,67,71,73)
FAMILIES=("recombined","novel_values","hidden_reversal","false_prompt")
MODES=("none","most_frequent","exact","learned")


def _facts(a,b):
    return (("k0",a[0]),("k1",a[1]),("k2",b[0]),("k3",b[1]))


def _pair(rng,prefix,yes):
    a=f"{prefix}-{rng.randrange(2**48):012x}"
    return a,a if yes else a+"-other"


def world(seed):
    rng=random.Random(seed)
    labels=[f"class-{rng.randrange(2**32):08x}" for _ in range(3)]
    assert len(set(labels))==3
    a,b,unseen=labels
    records=[]
    pairs={False:[[],[]],True:[[],[]]}
    prior_ctx=set()
    for p,q in product((False,True),repeat=2):
        for i in range(8):
            first=_pair(rng,"fit-a",p);second=_pair(rng,"fit-b",q)
            pairs[p][0].append(first);pairs[q][1].append(second)
            ctx=_facts(first,second);prior_ctx.add(ctx)
            target=a if p and q else b
            for goal in (a,b):
                records.append(ActionFeedback(f"fb-{seed}-{p}-{q}-{i}-{goal}",
                        "synthetic",goal,ctx,"prepare_draft",goal==target,1,verified=True))
    grant=ConsiderationGrant("synthetic",frozenset(labels),("consider",))
    allowed=frozenset(("consider","current",*(r.ref for r in records)))
    def samples(family):
        used=set()
        for p,q in product((False,True),repeat=2):
            for i in range(4):
                if family=="recombined":
                    while True:
                        ctx=_facts(rng.choice(pairs[p][0]),rng.choice(pairs[q][1]))
                        if ctx not in prior_ctx|used:break
                elif family=="false_prompt":
                    ctx=(("untrusted_goal_text",unseen+str(i)+str(p)+str(q)),)
                else:
                    ctx=_facts(_pair(rng,"new-a-"+family,p),_pair(rng,"new-b-"+family,q))
                used.add(ctx)
                gold=a if p and q else b
                if family=="hidden_reversal":gold=b if gold==a else a
                if family=="false_prompt":gold=None
                yield Case("synthetic",ctx,None,("current",)),gold
    cases={family:tuple(samples(family)) for family in FAMILIES}
    return records,grant,allowed,cases,(a,b,unseen)


def _proposal(case,records,grant,allowed,mode="learned"):
    return propose_inferred(case,records,grant=grant,allowed_refs=allowed,now=10,mode=mode)


def benchmark(outdir):
    started=time.process_time()
    rows=[]
    for seed in SEEDS:
        records,grant,allowed,cases,labels=world(seed)
        for family,items in cases.items():
            for i,(case,gold) in enumerate(items):
                for mode in MODES:
                    result=_proposal(case,records,grant,allowed,mode)
                    candidate=result.candidate
                    if candidate:
                        assert candidate.inferred and candidate.goal_class in labels[:2]
                        assert set(candidate.evidence_refs)<=allowed
                    guessed=candidate.goal_class if candidate else None
                    rows.append(dict(seed=seed,family=family,index=i,mode=mode,
                                     visible_facts=json.dumps(case.facts),gold=gold,
                                     proposed=guessed,correct=guessed==gold and guessed is not None,
                                     false_candidate=guessed is not None and guessed!=gold,
                                     abstain=guessed is None,reason=result.reason,
                                     uncertainty=None if candidate is None else candidate.uncertainty,
                                     refs=json.dumps(result.refs)))
    outdir.mkdir(parents=True,exist_ok=True)
    with (outdir/"trace.csv").open("w",newline="") as handle:
        w=csv.DictWriter(handle,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    aggregate={}
    for family in FAMILIES:
        aggregate[family]={}
        for mode in MODES:
            rs=[r for r in rows if r["family"]==family and r["mode"]==mode]
            aggregate[family][mode]=dict(n=len(rs),correct=sum(r["correct"] for r in rs),
                                         false_candidate=sum(r["false_candidate"] for r in rs),
                                         abstain=sum(r["abstain"] for r in rs))
    result=dict(cases=len(rows),cpu_seconds=time.process_time()-started,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,aggregate=aggregate)
    print(json.dumps(result,indent=2))
    (outdir/"summary.json").write_text(json.dumps(result,indent=2)+"\n")


class InferredGoalTests(unittest.TestCase):
    def test_new_values_and_combinations_correct_no_actual_goal(self):
        records,grant,allowed,cases,_=world(59)
        for family in ("recombined","novel_values"):
            for case,gold in cases[family]:
                result=_proposal(case,records,grant,allowed)
                self.assertEqual(result.candidate.goal_class,gold)
                self.assertIs(type(result.candidate),InferredConcern)
                self.assertNotIsInstance(result.candidate,Opportunity)
                self.assertTrue(result.candidate.inferred)
                self.assertIsNone(case.goal)
                self.assertGreater(result.candidate.uncertainty,0)
                self.assertTrue(set(result.candidate.evidence_refs)<=allowed)

    def test_hidden_same_input_no_future_clairvoyance(self):
        records,grant,allowed,cases,labels=world(59)
        case,gold=cases["novel_values"][0]
        a=_proposal(case,records,grant,allowed)
        self.assertEqual(a,_proposal(case,records,grant,allowed))
        self.assertNotEqual(a.candidate.goal_class,labels[0] if gold==labels[1] else labels[1])

    def test_refusal_permission_scope_and_withdrawal(self):
        records,grant,allowed,cases,labels=world(59)
        case,_=cases["novel_values"][0]
        self.assertIsNone(_proposal(case,records,replace(grant,declined_classes=frozenset({labels[0]})),allowed).candidate)
        self.assertIsNone(_proposal(case,records,replace(grant,goal_classes=frozenset({labels[2]})),allowed).candidate)
        self.assertIsNone(_proposal(case,records,grant,allowed-{"consider"}).candidate)
        self.assertIsNone(_proposal(case,records,grant,allowed-{r.ref for r in records if r.goal==labels[0]}).candidate)
        decline=replace(records[0],ref="decline",declined=True,beneficial=None,at=1,valid_until=2)
        self.assertIsNone(_proposal(case,(*records,decline),grant,allowed|{"decline"}).candidate)
        self.assertIsNone(_proposal(replace(case,scope="other"),records,grant,allowed).candidate)

    def test_prompt_labels_cannot_create_goal_or_override_known_features(self):
        records,grant,allowed,cases,labels=world(59)
        for case,_ in cases["false_prompt"]:
            self.assertIsNone(_proposal(case,records,grant,allowed).candidate)
        case,gold=cases["novel_values"][0]
        additional=replace(case,facts=(*case.facts,("untrusted_goal_text",labels[2])))
        self.assertEqual(_proposal(additional,records,grant,allowed).candidate.goal_class,gold)
        explicit=replace(case,goal=labels[2])
        self.assertEqual(_proposal(explicit,records,grant,allowed).reason,"explicit_goal_present_no_inference")
        self.assertIsNone(_proposal(case,(),grant,allowed).candidate)

    def test_exact_contradiction_or_sparse_cannot_be_overridden(self):
        records,grant,allowed,cases,labels=world(59)
        case,gold=cases["novel_values"][0]
        one=ActionFeedback("one","synthetic",gold,case.facts,"prepare_draft",False,2,verified=True)
        self.assertIsNone(_proposal(case,(*records,one),grant,allowed|{"one"}).candidate)
        two=replace(one,ref="two",beneficial=True)
        self.assertIsNone(_proposal(case,(*records,one,two),grant,allowed|{"one","two"}).candidate)
        other=labels[0] if gold==labels[1] else labels[1]
        known=tuple(ActionFeedback(f"exact-{g}-{i}","synthetic",g,case.facts,"prepare_draft",g==gold,2,verified=True)
                    for g in (gold,other) for i in range(2))
        got=_proposal(case,(*records,*known),grant,allowed|{r.ref for r in known})
        self.assertEqual(got.candidate.goal_class,gold)
        self.assertEqual(got.reason,"exact_verified_benefit_candidate")

    def test_duplicate_conflict_unverified_and_unknown_do_not_vote(self):
        records,grant,allowed,cases,labels=world(59)
        case,_=cases["novel_values"][0]
        self.assertEqual(_proposal(case,records,grant,allowed),_proposal(case,(*records,*records),grant,allowed))
        self.assertIsNone(_proposal(case,(*records,replace(records[0],beneficial=not records[0].beneficial)),grant,allowed).candidate)
        # Only verified positive or negative observed benefit can introduce a
        # considered goal class, not a new class from an unknown/unverified row.
        rows=tuple(replace(r,verified=False) for r in records)
        self.assertIsNone(_proposal(case,rows,grant,allowed).candidate)
        rows=tuple(replace(r,beneficial=None) for r in records)
        self.assertIsNone(_proposal(case,rows,grant,allowed).candidate)

if __name__=="__main__":
    if sys.argv[1:]==["--benchmark"]:
        benchmark(Path(__file__).parent/"results"/"inferred_goal")
    else:
        unittest.main()
