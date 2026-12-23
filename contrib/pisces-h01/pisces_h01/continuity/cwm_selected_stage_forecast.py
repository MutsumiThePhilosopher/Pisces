"""Prospective scoped Stage measurement suggestion, synthetic owner only.
No automatic registration in production; no Worker, scheduler, probe,
model prompting or fact store. Existing Stage plan and selected native
observation supply actual before/desired after hash; this is NOT causal
Worker proof or an inferred action law.
"""
from ..codec import Rejected,canonical,hashed,key,require
from .. import predict,probes
from .stage import Stage,Plan

SCHEMA="pisces.cwm.selected-stage-forecast/1"
def _no(reason):return dict(schema=SCHEMA,status="unknown",reason=reason,authority=None,
                            dispatch_authorized=False,worker_attribution="UNKNOWN")
def _sha(x):return type(x)is str and len(x)==64 and all(c in "0123456789abcdef"for c in x)
def suggest(reader,stage,plan,*,p_yes,horizon_ms):
    """Read-only owner fixture preview. Trusted local Stage/Plan object from
    actual existing Stage.compare; never accept model-supplied path/plan.
    Probability explicit owner experimental prior, NOT learned/calibrated.
    """
    try:
        j,g,profile=reader._context()
        require(j._owner and j._domain==g.grant.purpose=="synthetic"and
                type(stage)is Stage and type(plan)is Plan and stage.c is reader.r.control,
                "cwm_forecast_owner_scope")
        require(type(p_yes)in(int,float)and 0<p_yes<1 and type(horizon_ms)is int and 2<=horizon_ms<=10000,
                "cwm_forecast_fixture_prior")
        snapshot=reader.read()
        require(snapshot["status"]=="current_observed_snapshot","cwm_forecast_selected_source")
        obj=snapshot["object"];probes.relative(obj)
        expected=(stage.c.work/stage.c.cfg["probe_dir"]/obj).relative_to(stage.c.identity)
        require(plan.key==expected and _sha(plan.before)and _sha(plan.after)and
                plan.before==snapshot["source_sha"]and plan.after!=plan.before,
                "cwm_forecast_exact_selected_change")
        # Use actual existing Stage plan verification (read-only). The future
        # effect has NOT occurred: before remains the actual live hash.
        plans=stage.compare();require(plan in plans,"cwm_forecast_stage_plan")
        stage.validate(plans)
        target=dict(matcher="file/v1",object=obj,test="sha256",equals=plan.after)
        data=dict(target=target,outcomes=["yes","no"],probabilities=[p_yes,1-p_yes],
                  horizon_ms=horizon_ms,condition_refs=[],belief_refs=[])
        predict.validate("register",data)
        require(reader.validate(snapshot)==snapshot,"cwm_forecast_source_changed")
        reqid=key("selected-stage-forecast-fixture",j.control.root,j.grant,reader.inv.thread,
                  snapshot["source_refs"],plan.receipt(),data)
        body=dict(schema=SCHEMA,status="prospective_measurement_suggestion",data=data,
                  refs=snapshot["source_refs"],source_snapshot_digest=snapshot["packet_digest"],
                  plan_receipt=plan.receipt(),request_id=reqid,
                  probability_basis="explicit_fixture_prior_not_learned",meaning="future selected-file measurement only",
                  authority=None,dispatch_authorized=False,worker_attribution="UNKNOWN")
        return dict(body,suggestion_digest=hashed(body))
    except (Rejected,ValueError,KeyError,TypeError,AttributeError):
        return _no("selected_stage_forecast_unavailable")

def register_fixture_owner(reader,stage,plan,suggestion,*,p_yes,horizon_ms):
    """Explicit isolated synthetic owner test path only. Uses actual stock
    Runtime.propose (model proposal envelope accepted by native operator);
    NO autonomous production caller or new registered producer authority.
    Existing request deterministic ID prevents repeat registration.
    """
    expected=suggest(reader,stage,plan,p_yes=p_yes,horizon_ms=horizon_ms)
    require(expected.get("status")=="prospective_measurement_suggestion"and expected==suggestion,
            "cwm_forecast_preview_changed")
    r=reader.r;reqid=expected["request_id"]
    existing=r.db.execute("SELECT receipt,status FROM requests WHERE id=?",(reqid,)).fetchone()
    pid=r.propose("register",expected["data"],refs=tuple(expected["refs"]),request_id=reqid)
    row=r.db.execute("""SELECT p.created,p.start,p.deadline,p.target,p.owner,d.status,d.last_ref
          FROM predictions p JOIN decisions d ON d.prediction=p.id WHERE p.id=? AND p.branch=?""",(pid,r.control.root)).fetchone()
    require(row and row["created"]<row["start"]<row["deadline"]and row["target"]==canonical(expected["data"]["target"])and
            row["owner"]=="model","cwm_forecast_native_registration")
    require((existing is not None and existing["receipt"]==pid)or
            (row["status"]=="pending"and row["last_ref"]is None),"cwm_forecast_prospective")
    return dict(status="actual_native_fixture_prediction",prediction_ref=pid,request_id=reqid,
                duplicate=existing is not None,created=row["created"],start=row["start"],deadline=row["deadline"],
                native_status=row["status"],authority=None,dispatch_authorized=False,
                worker_attribution="UNKNOWN",production=False)
