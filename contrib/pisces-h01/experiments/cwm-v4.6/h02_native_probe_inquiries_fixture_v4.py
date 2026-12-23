"""Actual stock synthetic owner and Journal test of declaration-only binding.
Run against isolated patched archive, never real identity. No provider calls.
"""
import argparse,subprocess,tempfile,json
from pathlib import Path
from dataclasses import replace
from pisces_h01.config import Control
from pisces_h01 import runtime
from pisces_h01.codec import canonical,hashed,key,Rejected
from pisces_h01.continuity.journal import Journal,uuid4,replay
from pisces_h01.continuity.policy import Backend,Grant,Controls
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.cognition_motivation import Hypothesis,Probe
from pisces_h01.continuity.probe_inquiries import read_binding

class DisabledProvider:
    external=False;version="synthetic-disabled"
    def __init__(self,p):self.profile=p;self.calls=0
    async def run(self,*a,**kw):
        self.calls+=1;raise AssertionError("provider must not run")

def main(archive):
    with tempfile.TemporaryDirectory(prefix="pisces-inquiry-")as td:
        root=Path(td);identity=root/"identity";(identity/"trajectories").mkdir(parents=True);(identity/"workdir").mkdir()
        cp=subprocess.run([str(archive/"bin/traj"),"new","--traj_dir",str(identity/"trajectories"),"--slug","fixture"],
            cwd=identity,env={"PATH":"/usr/local/bin:/usr/bin:/bin","HOME":str(root),"TRAJ_DIR":str(identity/"trajectories")},
            check=True,text=True,capture_output=True,timeout=20)
        ctl=Control.create(root/"private",identity,cp.stdout.split()[0],dict(h01_enabled=True,identity_scope="informed_test"))
        t=[1700000000000];clock=lambda:t[0]
        a=Backend("codex","gpt-fixture","codex_ephemeral",1,("synthetic",),roles=("monolith",))
        b=Backend("deepseek","deepseek-fixture","text",1,("synthetic",),roles=("monolith",))
        cfg=Scheduling(image_cognition=True,image_recall=False,common_projection=True,h02_dynamics=True,background=3)
        def newgrant():return Grant(uuid4(),clock()+100000,100000,6,"codex",(a,b),mode="active",purpose="synthetic",scheduling=cfg)
        providers={"codex":DisabledProvider(a),"deepseek":DisabledProvider(b)}
        grant=newgrant();controls=Controls(grant,now=clock,monotonic=lambda:0.)
        j=Journal(ctl,clock=clock);k=key("image-probe-deck",ctl.root)
        question=dict(matcher="file/v1",object="config.json",test="field",field="rule",equals="yes")
        outcomes={}
        def snapshot():
            with runtime.session(ctl,now=clock)as r:
                r.drain()
                native=r.db.execute("SELECT n FROM cursor").fetchone()[0]
            return (j.cursor,j.frontier,native,hashed([(c,i,rec.ref,rec.data) for (c,i),rec in sorted(j.records.items())]))
        def check(loop,prop,expected,status):
            before=snapshot()
            result=read_binding(loop,prop,expected_target=expected)
            assert result["status"]==status,result
            assert result["authority"] is None and result["terminal_evidence"]=="UNKNOWN" and result["rank_modified"] is False
            assert snapshot()==before
            return result
        def bound(loop,hs,probe,expiry):
            c=dict(probe=probe.id,target=dict(question),objective="current_measurement_question",
                   terminal="independent_native_binary_observation",expires_at=expiry)
            ref=loop.register_probes(hs,(probe,),inquiry_criteria=(c,))
            c["target"]["equals"]="changed_input"
            assert j.get("cursor",k).data["inquiries"]["rows"][0]["target"]==question
            return ref
        def mk(tid):
            w=j.get("workset",tid);p=(uuid4(),uuid4())
            hs=tuple(Hypothesis(x,1.,(w.ref,))for x in p)
            return hs,Probe(uuid4(),"synthetic",tid,((p[0],.9),(p[1],.1)),1.,(w.ref,))
        def prop(loop,tid):
            tr,w=Threads(j).get(tid)
            rows=loop.h02_probes(tr,w,{"synthetic"})
            assert len(rows)==1,rows
            return rows[0]
        with j.owner("fixture",grant.id,domain="synthetic"):
            threads=Threads(j);tid=threads.open("Synthetic declared measurement",delta=dict(note="Fixture inquiry."))
            other=threads.open("Unrelated synthetic task",delta=dict(note="Independent task."))
            g=Gateway(j,controls,providers,workspace=True,common_attention=True,multi_reflections=True);loop=g.image_cognition
            hs,p=mk(tid)
            legacy=loop.register_probes(hs,(p,))
            assert set(j.get("cursor",k).data)=={"hypotheses","probes","refs"}
            outcomes["legacy_unbound"]=check(loop,prop(loop,tid),question,"unavailable")["status"]
            saved=bound(loop,hs,p,clock()+5000);current=prop(loop,tid)
            result=check(loop,current,question,"declared_inquiry_only")
            assert result["deck_ref"]==saved and result["criterion"]["target"]==question
            result["criterion"]["target"]["equals"]="changed_output"
            assert check(loop,current,question,"declared_inquiry_only")["criterion"]["target"]==question
            outcomes["signed_and_copy_isolated"]=True
            outcomes["wrong_target"]=check(loop,current,dict(question,equals="different"),"unavailable")["status"]
            outcomes["wrong_thread"]=check(loop,replace(current,thread=other),question,"unavailable")["status"]
            bad=dict(probe=p.id,target=dict(question,matcher="qualitative"),objective="current_measurement_question",
                     terminal="independent_native_binary_observation",expires_at=clock()+5000)
            before=snapshot()
            try:loop.register_probes(hs,(p,),inquiry_criteria=(bad,))
            except Rejected:outcomes["unsupported_native_target"]="rejected"
            else:raise AssertionError("invalid target admitted")
            assert snapshot()==before
            loop.register_probes(hs,(p,));outcomes["withdrawn_old"]=check(loop,current,question,"unavailable")["status"]
            bound(loop,hs,p,clock()+5000);current=prop(loop,tid);tr,_=threads.get(tid)
            threads.revise(tid,tr.version,dict(note="New actual work revision."))
            outcomes["stale_workset"]=check(loop,current,question,"unavailable")["status"]
            hs,p=mk(tid);bound(loop,hs,p,clock()+5000);current=prop(loop,tid)
            t[0]+=5000;outcomes["expired"]=check(loop,current,question,"unavailable")["status"]
            bound(loop,hs,p,clock()+5000);current=prop(loop,tid)
            outcome=check(loop,current,question,"declared_inquiry_only")
            view=replay(ctl)
            assert view.get("cursor",k)==j.get("cursor",k) and view.frontier==j.frontier
            outcomes["cold_native_replay"]=True
            controls.stop("stop")
            outcomes["native_stop"]=check(loop,current,question,"unavailable")["status"]
        print(json.dumps({"stage":"pre-reopen","checks":outcomes},sort_keys=True),flush=True)
        grant=newgrant();controls=Controls(grant,now=clock,monotonic=lambda:0.)
        j=Journal(ctl,clock=clock)
        with j.owner("fixture",grant.id,domain="synthetic"):
            g=Gateway(j,controls,providers,workspace=True,common_attention=True,multi_reflections=True)
            outcomes["old_grant_epoch"]=check(g.image_cognition,current,question,"unavailable")["status"]
            assert j.grant!=outcome["grant"] and j.epoch!=outcome["epoch"]
        assert sum(x.calls for x in providers.values())==0
        return dict(status="PASS_NATIVE_DECLARED_INQUIRY_ONLY",checks=outcomes,provider_calls=0,rank_modified=False,
                    actual_selected=False,authority=None,worker="NOT_RUN",production=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--archive",required=True);a=p.parse_args()
    print(json.dumps(main(Path(a.archive).resolve()),sort_keys=True))
