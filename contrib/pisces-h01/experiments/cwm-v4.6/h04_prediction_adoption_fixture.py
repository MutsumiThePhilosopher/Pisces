"""Actual signed native prediction settlements adopted after publication.
No Worker/model provider or new observation-adoption calls.
"""
import argparse,hashlib,json,pathlib,subprocess,tempfile
from contextlib import closing
from unittest.mock import patch
from pisces_h01 import runtime,experience,events,candidates,predict
from pisces_h01.config import Control
from pisces_h01.codec import Rejected
from pisces_h01.store import value,rows,connect,state_digest

def forecast(target):return dict(target=target,outcomes=["yes","no"],probabilities=[.8,.2],horizon_ms=1000)
def rejected(fn):
    try:fn()
    except Rejected:return
    raise AssertionError("inadmissible prediction adoption")
def check(c):
    clock=[1700000000000];now=lambda:clock[0]
    folder=c.work/c.cfg["probe_dir"];folder.mkdir()
    obj="measured.json";other="absent.json";dest=folder/obj;ready=b'{"phase":"ready"}'
    with runtime.session(c,now=now) as r:
        yes=r.propose("register",forecast(dict(matcher="file/v1",object=obj,test="sha256",equals=hashlib.sha256(ready).hexdigest())))
        no=r.propose("register",forecast(dict(matcher="file/v1",object=other,test="exists")))
        expired=r.propose("register",forecast(dict(matcher="file/v1",object=obj,test="field",field="unread",equals="x")))
        rejected(lambda:r.adopt_prediction_measurement(yes))
        assert value(r.db,"SELECT count(*) FROM episodes")==0
        clock[0]+=100;dest.write_bytes(ready)
        a=r.probe(obj,"phase");b=r.probe(other)
        assert value(r.db,"SELECT count(*) FROM episodes")==0
        def resolution(pid):return value(r.db,"SELECT last_ref FROM decisions WHERE prediction=?",(pid,))
        ra,rb=resolution(yes),resolution(no)
        assert ra and rb and ra!=rb
        ea=r.adopt_prediction_measurement(ra);eb=r.adopt_prediction_measurement(rb)
        assert r.adopt_prediction_measurement(ra)==ea
        assert value(r.db,"SELECT count(*) FROM episodes")==2
        assert value(r.db,"SELECT count(*) FROM episode_steps")==6
        assert value(r.db,"SELECT count(*) FROM episodes WHERE topics=?",(json.dumps(["reported_prediction_measurement"],separators=(",",":")),))==2
        allow=lambda ref:True # full known isolated fixture owner, negative controls below
        x=experience.owner_prediction_adoption(r.store,ea,ra,allow)
        y=experience.owner_prediction_adoption(r.store,eb,rb,allow)
        assert (x["registration_ref"],x["measurement_ref"],x["prediction_status"],x["actual"])==(yes,a,"verified","yes")
        assert (y["registration_ref"],y["measurement_ref"],y["prediction_status"],y["actual"])==(no,b,"contradicted","no")
        assert x["actor"]==y["actor"]=="unassigned" and x["goal"]==y["goal"]=="unknown"
        # Check actual original() calls, not only eventual denied output.
        seen=[]; original=r.store.adapter.original; native_ref=r.store.ref
        checked=[]
        def read(db,ref):
            seen.append(ref)
            return original(db,ref)
        def indexed(ref,*a,**kw):
            checked.append(ref)
            return native_ref(ref,*a,**kw)
        with patch.object(r.store.adapter,"original",side_effect=read),patch.object(r.store,"ref",side_effect=indexed):
            for ref in [ea,*x["source_refs"]]:
                seen.clear();checked.clear()
                rejected(lambda ref=ref:experience.owner_prediction_adoption(r.store,ea,ra,lambda s:s!=ref))
                assert ref not in seen and ref not in checked,(ref,seen,checked)
            # Accepted request/identity source remains index-only, no raw read.
            seen.clear();checked.clear()
            assert experience.owner_prediction_adoption(r.store,ea,ra,allow)==x
            assert set(seen)=={ea,ra,yes,a},seen
            assert set(x["source_refs"])<=set(checked)
            # Current authorization is checked again at return.
            calls=[]
            def revoke_late(ref):
                calls.append(ref)
                return not(ref==ea and calls.count(ea)>3)
            rejected(lambda:experience.owner_prediction_adoption(r.store,ea,ra,revoke_late))
        assert x["measurement_time"]==x["measurement_observed_at"]==clock[0]
        assert x["measurement_time"]<=x["source_time"]
        # Same observation remains existing source, not another adopted episode.
        assert value(r.db,"SELECT count(*) FROM observations")==2
        assert not experience.episodes(r.db,{})
        for pool in (list(candidates._gather(r,now())),candidates.rank(r,None,"normal")):
            assert all(q["target"] not in (ea,eb) and not set(q["refs"])&{ea,eb} for q in pool)
        clock[0]+=1100;r.tick()
        e=resolution(expired)
        assert value(r.db,"SELECT status FROM decisions WHERE prediction=?",(expired,))=="expired_unobserved"
        rejected(lambda:r.adopt_prediction_measurement(e))
        assert value(r.db,"SELECT count(*) FROM episodes")==2
        # Actual additional file change is distinct present evidence; old
        # prediction measurement remains a dated observation, not current fact.
        dest.write_bytes(b'{"phase":"closed"}');clock[0]+=10;r.probe(obj,"phase")
        assert experience.owner_prediction_adoption(r.store,ea,ra,allow)==x
        assert value(r.db,"SELECT count(*) FROM episodes")==2
        r.drain();live=state_digest(r.db)
        ix=rows(r.db,"SELECT * FROM episodes ORDER BY seq,id")
        sx=rows(r.db,"SELECT * FROM episode_steps ORDER BY step,episode")
    alt=c.directory/"prediction-adoption-cold.sqlite"
    assert not alt.exists() and alt!=c.view
    replay=runtime.replay(c,alt);assert replay["digest"]==live
    with closing(connect(alt,read_only=True)) as db:
        assert rows(db,"SELECT * FROM episodes ORDER BY seq,id")==ix
        assert rows(db,"SELECT * FROM episode_steps ORDER BY step,episode")==sx
        assert not experience.episodes(db,{})
    with runtime.session(c,now=now) as r:
        assert state_digest(r.db)==live
        assert experience.owner_prediction_adoption(r.store,eb,rb,allow)==y
    return dict(adopted_prediction_measurement_rows=2,actual_confirmed=1,actual_contradicted=1,
                expired_denied=True,pending_denied=True,source_closure_current_checks=len(x["source_refs"])+1,denied_source_never_dereferenced=True,raw_request_never_read=True,late_revoke_denied=True,
                no_extra_observation_adoptions=True,duplicate_dedup=True,legacy_hidden=True,
                native_rank_hidden=True,dated_after_actual_change=True,cold_replay=True,source_digest=live,
                worker_origin=False,goal_verification=False,production=False)
def check_overlap(c):
    # Same real physical observation can settle two distinct forecasts.
    # Stock episode_steps has compound key (step,episode), not unique step.
    clock=[1700000005000];now=lambda:clock[0]
    obj="overlap.json";raw=b'{"phase":"shared"}'
    with runtime.session(c,now=now) as r:
        start=value(r.db,"SELECT count(*) FROM episodes")
        p=r.propose("register",forecast(dict(matcher="file/v1",object=obj,test="exists")))
        q=r.propose("register",forecast(dict(matcher="file/v1",object=obj,test="sha256",equals=hashlib.sha256(raw).hexdigest())))
        clock[0]+=100
        (c.work/c.cfg["probe_dir"]/obj).write_bytes(raw)
        source=r.probe(obj,"phase")
        refs=[value(r.db,"SELECT last_ref FROM decisions WHERE prediction=?",(x,)) for x in (p,q)]
        assert all(refs) and refs[0]!=refs[1]
        ids=[r.adopt_prediction_measurement(x) for x in refs]
        assert ids[0]!=ids[1]
        assert value(r.db,"SELECT count(*) FROM episodes")==start+2
        assert value(r.db,"SELECT count(*) FROM episode_steps WHERE step=?",(source,))==2
        for eid,ref in zip(ids,refs):
            x=experience.owner_prediction_adoption(r.store,eid,ref,lambda _:True)
            assert x["measurement_ref"]==source and x["actor"]=="unassigned" and x["goal"]=="unknown"
        assert r.adopt_prediction_measurement(refs[0])==ids[0]
        r.drain();digest=state_digest(r.db)
    alt=c.directory/"prediction-overlap-cold.sqlite"
    assert not alt.exists() and alt!=c.view
    assert runtime.replay(c,alt)["digest"]==digest
    return dict(shared_measurement_two_distinct_episodes=True,overlap_cold_replay=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--archive",required=True,type=pathlib.Path);a=p.parse_args();archive=a.archive.resolve()
    assert archive in pathlib.Path(runtime.__file__).resolve().parents
    with tempfile.TemporaryDirectory(prefix="h04-prediction-adoption-") as d:
        root=pathlib.Path(d);identity=root/"identity"
        for sub in ("workdir","memories","skills","trajectories"):(identity/sub).mkdir(parents=True)
        cp=subprocess.run([str(archive/"bin/traj"),"new","--traj_dir",str(identity/"trajectories"),"--slug","fixture"],cwd=identity,
            env={"PATH":"/usr/local/bin:/usr/bin:/bin","TRAJ_DIR":str(identity/"trajectories")},capture_output=True,text=True,check=True,timeout=20)
        c=Control.create(root/"private",identity,cp.stdout.split()[0],dict(h01_enabled=True,identity_scope="informed_test"))
        out=check(c)
        print(json.dumps({"stage":"direct",**out},sort_keys=True),flush=True)
        out.update(check_overlap(c))
    print(json.dumps(out,sort_keys=True))
if __name__=="__main__":main()
