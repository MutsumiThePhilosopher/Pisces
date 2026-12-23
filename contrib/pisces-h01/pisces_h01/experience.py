"""Autobiographical links, operator-attested digital accounts, revisable relationship claims."""
from __future__ import annotations

import json

from . import world, events, probes
from .codec import (array, canonical, fields, flag, hashed, key, name, public_data, require,
                    text, uid, unique_ids, one)
from .store import rows, value

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
  id TEXT PRIMARY KEY, network TEXT, handle TEXT, visible INTEGER, contact INTEGER,
  created_ref TEXT, authorization TEXT);
CREATE TABLE IF NOT EXISTS messages (
  step TEXT PRIMARY KEY, account TEXT, entity TEXT, received INTEGER, receipt TEXT);
CREATE TABLE IF NOT EXISTS relations (
  id TEXT PRIMARY KEY, account TEXT, kind TEXT, value TEXT, message TEXT, source TEXT,
  created INTEGER, active INTEGER, withdrawn_by TEXT, owner TEXT, evidence TEXT);
CREATE INDEX IF NOT EXISTS relation_owner ON relations(account,active);
CREATE TABLE IF NOT EXISTS episodes (
  id TEXT PRIMARY KEY, started INTEGER, ended INTEGER, steps TEXT, topics TEXT, participants TEXT,
  goals TEXT, basis TEXT, linked TEXT, source TEXT, seq INTEGER, access_scope TEXT);
CREATE TABLE IF NOT EXISTS episode_steps (
  step TEXT, episode TEXT, PRIMARY KEY(step,episode));
"""

DURABLE = {"thought", "observation", "action", "message", "merge", "goal", "memory", "recap",
           "idle", "shell-output", "final", "shellm-run"}
KINDS = {"preference", "commitment", "unknown", "referent", "withdraw"}


def account_id(network, handle):
    return "acct:" + key("account", name(network), text(handle, 128))


def require_visible(db, account):
    require(value(db, "SELECT visible FROM accounts WHERE id=?", (name(account),)), "account_access")


def quarantined(db):
    # Shared upstream histories do not enforce user isolation. A visibility
    # withdrawal closes the identity to model access, including old prompts.
    return bool(value(db, "SELECT 1 FROM accounts WHERE NOT visible LIMIT 1"))


def attest(store, step, network, handle):
    """The operator must verify bridge origin. The native source string alone is not trust."""
    db = store.db
    row = store.ref(step)
    require(row["branch"] == store.control.root and row["kind"] == "message", "not_message")
    native = store.adapter.original(db, step)
    require(native.get("from") == handle and native.get("source") == "chat", "message_origin")
    account = account_id(network, handle)
    require(not value(db, "SELECT 1 FROM messages WHERE step=?", (step,)), "already_attested")
    if value(db, "SELECT 1 FROM accounts WHERE id=?", (account,)):
        require_visible(db, account)
    return dict(op="attest", step=step, account=account, network=network, handle=handle,
                received=row["ts"])


def _signed_message(db, b):
    p, sid = b["payload"], b["event_id"]
    account, message, step = p["account"], "msg:" + p["step"], p["step"]
    db.execute("INSERT OR IGNORE INTO accounts VALUES(?,?,?,1,0,?,?)",
               (account, p["network"], p["handle"], sid, sid))
    db.execute("INSERT INTO messages VALUES(?,?,?,?,?)", (step, account, message, p["received"], sid))
    for entity, kind, label in ((account, "account", p["handle"]), (message, "message", step)):
        db.execute("INSERT OR IGNORE INTO entities VALUES(?,?,?,?,'world','digital')",
                   (entity, kind, label, sid))
    prop = dict(predicate="account.sent", args=[{"entity": account}, {"entity": message}],
                valid_from=p["received"], valid_to=p["received"]+1)
    return {world.provide(db, b, prop, True, "instrumented_observation", p["network"],
                          step, "attested digital message", ref=step, owner="bridge", access=account)}


def validate_relation(data, *, operator=False):
    fields(data, ["kind", "message"], ["value", "withdraw", "prop", "polarity"])
    kind = one(data["kind"], KINDS | ({"report"} if operator else set()))
    uid(data["message"])
    if kind == "withdraw":
        fields(data, ["kind", "message", "withdraw"])
        uid(data["withdraw"])
    elif kind == "report":
        fields(data, ["kind", "message", "prop"], ["polarity"])
        world.atom(data["prop"])
        flag(data.get("polarity", True))
    else:
        fields(data, ["kind", "message", "value"])
        text(data["value"], 240)
        if kind == "referent":
            name(data["value"])


def bind_relation(store, data, *, operator=False):
    db = store.db
    validate_relation(data, operator=operator)
    msg = db.execute("SELECT * FROM messages WHERE step=?", (data["message"],)).fetchone()
    require(msg, "unattested")
    account, kind = msg["account"], data["kind"]
    require_visible(db, account)
    refs = [msg["step"], msg["receipt"]]
    if kind == "withdraw":
        existing = db.execute("SELECT * FROM relations WHERE id=? AND active AND account=?",
                              (data["withdraw"], account)).fetchone()
        require(existing and (operator or existing["owner"] == "model"), "withdraw_denied")
        refs.append(existing["id"])
    elif kind == "referent":
        entity = db.execute("SELECT * FROM entities WHERE id=?", (data["value"],)).fetchone()
        require(entity and entity["kind"] == "person_hypothesis", "referent_kind")
        refs.append(entity["created_ref"])
    elif kind == "report":
        world.atom(data["prop"], db)
    elif kind in ("preference", "commitment") and operator:
        original = store.adapter.original(db, msg["step"])
        require(data["value"] in original.get("content", ""), "not_explicit")
    return dict(data, account=account), refs


def relation(db, b):
    p, sid = b["payload"], b["event_id"]
    if p["op"] == "attest":
        return _signed_message(db, b)
    account, kind = p["account"], p["kind"]
    if kind == "withdraw":
        eids = value(db, "SELECT evidence FROM relations WHERE id=?", (p["withdraw"],))
        db.execute("UPDATE relations SET active=0,withdrawn_by=? WHERE id=?", (sid, p["withdraw"]))
        return world.revoke(db, b, json.loads(eids))
    eids, changed = [], set()
    label = "hypothesis"
    val = p.get("value")
    if kind == "referent":
        prop = dict(predicate="possibly_refers_to", args=[{"entity": account}, {"entity": val}])
        eids.append(sid)
        changed.add(world.provide(db, b, prop, True, label, account, account,
                                  "possible referent", ref=p["message"], owner="relation",
                                  access=account))
    elif kind == "report":
        label = "external_report"
        prop = p["prop"]
        val = world.atom_id(world.atom(prop))
        claims = dict(predicate="message.claims", args=[{"entity": "msg:" + p["message"]}, val])
        eids.extend([sid, key("claim", sid)])
        for arg, sign, eid in [(prop, p.get("polarity", True), sid), (claims, True, eids[1])]:
            changed.add(world.provide(db, b, arg, sign, label, account, account, "attributed report",
                                      eid=eid, ref=p["message"], owner="relation", access=account))
    elif kind == "unknown":
        label = "unknown"
    elif b["producer"] == "operator":
        label = "explicit_statement"
    db.execute("INSERT INTO relations VALUES(?,?,?,?,?,?,?,1,NULL,?,?)",
               (sid, account, kind, val, p["message"], label, b["observed_at"],
                b["producer"], canonical(eids)))
    return changed


def policy(db, p):
    fields(p, ["account", "visible", "contact", "reason"])
    require_visible(db, p["account"])
    flag(p["visible"])
    # This projection has no outbox. Explicit preference alone never grants
    # permission to deliver messages through the operator's gateway.
    require(not flag(p["contact"]) or p["visible"], "inconsistent_contact")
    text(p["reason"], 320)
    return value(db, "SELECT authorization FROM accounts WHERE id=?", (p["account"],))


def authorize(db, b):
    p, sid = b["payload"], b["event_id"]
    db.execute("UPDATE accounts SET visible=?,contact=?,authorization=? WHERE id=?",
               (p["visible"], p["contact"], sid, p["account"]))
    if p["visible"]:
        return set()
    db.execute("UPDATE relations SET active=0,withdrawn_by=? WHERE account=? AND active",
               (sid, p["account"]))
    return world.revoke(db, b, [r[0] for r in db.execute(
        "SELECT id FROM evidence WHERE access_scope=? AND active", (p["account"],))])


def relations(db, account):
    require_visible(db, account)
    a = dict(db.execute("SELECT * FROM accounts WHERE id=?", (account,)).fetchone())
    a["messages"] = rows(db, "SELECT * FROM messages WHERE account=? ORDER BY received,step", (account,))
    a["entries"] = rows(db, "SELECT * FROM relations WHERE account=? ORDER BY rowid", (account,))
    a["shared_episodes"] = [r[0] for r in db.execute(
        "SELECT id FROM episodes WHERE ? IN (SELECT value FROM json_each(participants)) ORDER BY seq",
        (account,))]
    a["external_delivery"] = False
    return a


def validate_episode(data):
    fields(data, ["steps", "topics"], ["goals", "belief_refs", "links"])
    unique_ids(data["steps"], 32, 1)
    for topic in array(data["topics"], 10, 1):
        text(topic, 64)
    for k in ("goals", "belief_refs", "links"):
        unique_ids(data.get(k, []), 8)


def _accessible(db, row):
    require(row["source"]!="observer_adopted", "owner_local_experience")
    for account in json.loads(row["participants"]):
        require_visible(db, account)


def bind_episode(store, data):
    db = store.db
    times, participants, refs, basis = [], set(), [], []
    for sid in data["steps"]:
        s = store.ref(sid)
        if s["kind"] == "h01":
            require(value(db, "SELECT kind FROM events WHERE id=?", (sid,))
                    in ("observation.recorded", "prediction.resolved", "belief.revised",
                        "soma.sampled", "relation.changed"), "episode_event")
        else:
            require(s["kind"] in DURABLE, "episode_step")
        if s["kind"] == "message":
            account = value(db, "SELECT account FROM messages WHERE step=?", (sid,))
            require(account, "unattested")
            require_visible(db, account)
            participants.add(account)
        times.append((s["seq"], s["ts"], sid))
        refs.append(sid)
    last = max(times)[0]
    for goal in data.get("goals", []):
        target = store.ref(goal)
        require(target["kind"] in ("thought", "action", "goal", "memory") and target["seq"] <= last,
                "goal_time")
        refs.append(goal)
    for aid in data.get("belief_refs", []):
        h = db.execute("SELECT * FROM revisions WHERE atom=? AND seq<=? ORDER BY seq DESC LIMIT 1",
                       (aid, last)).fetchone()
        require(h, "future_belief")
        basis.append({"atom": aid, "revision": h["revision_ref"],
                      "then": json.loads(h["current"])["status"]})
        refs.append(h["revision_ref"])
    for link in data.get("links", []):
        row = db.execute("SELECT * FROM episodes WHERE id=?", (link,)).fetchone()
        require(row, "episode_link")
        _accessible(db, row)
        refs.append(link)
    return dict(steps=[s[2] for s in sorted(times)], started=min(s[1] for s in times),
                ended=max(s[1] for s in times), topics=data["topics"], participants=sorted(participants),
                goals=data.get("goals", []), basis=basis, links=data.get("links", [])), refs


def link(db, b, seq):
    p = b["payload"]
    db.execute("INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
               (b["event_id"], p["started"], p["ended"], canonical(p["steps"]),
                canonical(p["topics"]), canonical(p["participants"]), canonical(p["goals"]),
                canonical(p["basis"]), canonical(p["links"]), "model_proposal", seq, "identity"))
    for ref in p["steps"]:
        db.execute("INSERT INTO episode_steps VALUES(?,?)", (ref, b["event_id"]))



def adoption_data(store, source):
    """Read only an exact accepted signed root observation, never arbitrary raw text."""
    require(store.control.cfg["identity_scope"]=="informed_test", "isolated_adoption_scope")
    return _observation(store, source)


def _observation(store, source):
    require(not quarantined(store.db), "identity_quarantined")
    row=store.ref(source)
    require(row["branch"]==store.control.root and row["kind"]=="h01", "adoption_source")
    b=events.verify(store.control,store.adapter.original(store.db,source))
    require(b["kind"]=="h01.observation.recorded" and b["producer"]=="observer"
            and b["mode"]=="actual" and b["branch_id"]==store.control.root, "adoption_observation")
    # Closure checked under existing native Store.ref, not a model supplied claim.
    for ref in b["causal_refs"]:
        store.ref(ref)
    p=b["payload"]
    require(p.get("matcher")=="file/v1" and p.get("covered") is True
            and type(p.get("detail")) is dict and type(p["detail"].get("exists")) is bool,
            "adoption_covered_file_observation")
    require(value(store.db,"SELECT 1 FROM observations WHERE id=? AND covered", (source,)),
            "adoption_accepted_observation")
    return dict(schema="experience.adopted/1",source_ref=source,source_hash=hashed(b),
                source_class="observed",scope="owner_local",actor="unassigned",
                goal="unknown",source_time=b["observed_at"])

def adopt(store,b,seq):
    """Existing replay reducer only. Persist an index, not a second fact."""
    p=b["payload"]
    if p.get("schema") == "experience.adopted/paired/1":
        from .continuity.cwm_experience import reduce_adoption
        return reduce_adoption(store, b, seq)
    if p.get("schema")=="experience.adopted/prediction-measurement/1":
        return adopt_prediction_measurement(store,b,seq)
    fields(p,["schema","source_ref","source_hash","source_class","scope","actor","goal","source_time"])
    source=p["source_ref"]
    require(b["producer"]=="operator" and b["mode"]=="actual"
            and b["branch_id"]==store.control.root and b["causal_refs"]==[source]
            and b["event_id"]==events.event_id(store.control.root,"experience.adopted",source)
            and p==adoption_data(store,source), "adoption_binding")
    _index_observation(store.db, b["event_id"], p, seq)


def _index_observation(db, eid, p, seq):
    source = p["source_ref"]
    db.execute("INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
               (eid,p["source_time"],p["source_time"],canonical([source]),
                canonical(["observed_file_probe"]),canonical([]),canonical([]),
                canonical([]),canonical([]),"observer_adopted",seq,"owner_local"))
    db.execute("INSERT INTO episode_steps VALUES(?,?)",(source,eid))

def _adopted_row(store,eid,source):
    """Current exact owner-local metadata; ordinary episodes() hides this row."""
    p=adoption_data(store,source)
    row=store.db.execute("SELECT * FROM episodes WHERE id=? AND source='observer_adopted' AND access_scope='owner_local'",(eid,)).fetchone()
    require(row and json.loads(row["steps"])==[source],"adoption_index")
    adopted=events.verify(store.control,store.adapter.original(store.db,eid))
    require(adopted["kind"]=="h01.experience.adopted" and adopted["producer"]=="operator"
            and adopted["causal_refs"]==[source] and adopted["payload"]==p,"adoption_index_binding")
    return dict(id=eid,source_ref=source,source_class="observed",source_hash=p["source_hash"],
                source_time=p["source_time"],scope="owner_local",actor="unassigned",goal="unknown")

def owner_adoption(store,eid,source,source_allowed):
    """Trusted fixture owner-only reader; callback is not model-facing or stored."""
    require(callable(source_allowed) and source_allowed(source),"adoption_current_scope")
    out=_adopted_row(store,eid,source)
    require(source_allowed(source),"adoption_current_scope")
    return out

def _permit(ref,source_allowed):
    if source_allowed is not None:
        require(callable(source_allowed) and source_allowed(ref),"adoption_current_scope")

def _verified_native(store,ref,kind,producer,source_allowed=None):
    _permit(ref,source_allowed)
    s=store.ref(ref)
    require(s["branch"]==store.control.root and s["kind"]=="h01","prediction_adoption_source")
    b=events.verify(store.control,store.adapter.original(store.db,ref))
    require(b["kind"]=="h01."+kind and b["producer"]==producer
            and b["mode"]=="actual" and b["branch_id"]==store.control.root
            and b["event_id"]==ref,"prediction_adoption_source")
    return s,b

def prediction_adoption_data(store,resolution,source_allowed=None):
    """ONLY published direct independent file measurement, no inference."""
    require(store.control.cfg["identity_scope"]=="informed_test","isolated_adoption_scope")
    return _measurement(store, resolution, source_allowed)


def _measurement(store, resolution, source_allowed=None, *, cited_prediction=None):
    require(not quarantined(store.db),"identity_quarantined")
    db=store.db
    rs,b=_verified_native(store,resolution,"prediction.resolved","engine",source_allowed)
    p=b["payload"]
    require(p.get("reason")=="observed" and (p.get("status"),p.get("actual")) in
            (("verified","yes"),("contradicted","no")),"prediction_not_direct_measurement")
    # Initial narrow experiment: no conditional/basis inference or later revision.
    require(not p.get("conditions") and not p.get("basis") and p.get("previous") in (None,p.get("prediction")),
            "prediction_adoption_complex_basis")
    evidence=p.get("evidence")
    require(type(evidence) is list and len(evidence)==1,"prediction_adoption_evidence")
    obs=evidence[0];pid=p["prediction"]
    # Require each newly disclosed child before fetching its row or original.
    _permit(pid,source_allowed)
    _permit(obs,source_allowed)
    ps,reg=_verified_native(store,pid,"prediction.registered","model",source_allowed)
    os,ob=_verified_native(store,obs,"observation.recorded","observer",source_allowed)
    require(ps["seq"]<os["seq"]<rs["seq"],"prediction_adoption_time")
    causes = reg["causal_refs"]
    require(len(causes) == 2 or (cited_prediction is not None and len(causes) == 3
            and causes[-1] == store.control.root), "prediction_adoption_complex_source")
    request, anchor = causes[:2]
    if cited_prediction is None:
        require(anchor == store.control.root and ob["causal_refs"] == [anchor],
                "prediction_adoption_complex_source")
    else:
        # The live boundary probes only pending commitments. The accepted
        # registration came from the ordinary run-bound proposal channel.
        require(pid == cited_prediction and ob["causal_refs"] == [pid],
                "prediction_adoption_uncited")
        parent = store.ref(anchor)
        require(parent["branch"] == store.control.root and
                (anchor == store.control.root and len(causes) == 2 or parent["kind"] == "shellm-run"),
                "prediction_adoption_anchor")
    # The stock reducer verified the native request, then bound the signed
    # registration receipt to its pending row. No raw request is read here.
    _permit(request,source_allowed)
    _permit(anchor,source_allowed)
    rq=store.ref(request)
    rr=db.execute("SELECT receipt,status FROM requests WHERE id=?",(request,)).fetchone()
    require(rq["kind"]=="h01.request" and rq["branch"]==store.control.root
            and rr and rr["receipt"]==pid and rr["status"]=="accepted"
            and reg["payload"].get("op")=="register"
            and pid==events.event_id(store.control.root,"receipt",request),"prediction_adoption_request")
    require(b["causal_refs"] and b["causal_refs"][0]==obs
            and set(b["causal_refs"])=={obs,pid},"prediction_adoption_closure")
    # Stock engine effect publishing verifies expected spec before marking published.
    fx=db.execute("SELECT origin,published FROM effects WHERE id=?",(resolution,)).fetchone()
    require(fx and fx["published"]==1 and fx["origin"]==obs
            and resolution==events.event_id(store.control.root,"prediction.resolved",obs,p),"prediction_adoption_unpublished")
    pr=db.execute("SELECT * FROM predictions WHERE id=?",(pid,)).fetchone()
    d=db.execute("SELECT * FROM decisions WHERE prediction=?",(pid,)).fetchone()
    o=db.execute("SELECT * FROM outcomes WHERE id=?",(resolution,)).fetchone()
    require(pr and d and o and pr["branch"]==store.control.root and pr["seq"]==ps["seq"]
            and d["last_ref"]==resolution and d["status"]==o["status"]==p["status"]
            and d["sample_at"]==o["sample_at"]==p["sample_at"]==ob["occurred_at"]
            and o["prediction"]==pid and o["actual"]==p["actual"] and o["reason"]=="observed"
            and json.loads(o["evidence"])==evidence and p["commitment"]==pr["digest"],
            "prediction_adoption_index")
    require(not json.loads(pr["conditions"]) and not json.loads(pr["basis"]),"prediction_adoption_complex_basis")
    target=json.loads(pr["target"])
    q=ob["payload"]
    oq=db.execute("SELECT * FROM observations WHERE id=?",(obs,)).fetchone()
    require(oq and oq["branch"]==store.control.root and oq["seq"]==os["seq"]
            and oq["matcher"]==q["matcher"] and oq["object"]==q["object"]
            and json.loads(oq["detail"])==q["detail"] and oq["covered"]==1
            and oq["occurred"]==ob["occurred_at"] and oq["observed"]==ob["observed_at"],
            "prediction_adoption_observation_index")
    require(reg["payload"]["target"]==target and target["matcher"]==pr["matcher"]==q["matcher"]=="file/v1"
            and target["object"]==pr["object"]==q["object"] and q["covered"] is True
            and pr["start"]<=ob["occurred_at"]<=pr["deadline"]
            and probes.classify(target,q["detail"])==p["actual"],"prediction_adoption_measurement")
    # Verify immediate causal dependencies for every cited source using native
    # existing Store.ref. Exact read permit later must authorize these too.
    refs=list(dict.fromkeys([resolution,pid,obs,*reg["causal_refs"],*ob["causal_refs"]]))
    require(len(refs)<=32,"prediction_adoption_ref_cap")
    for ref in refs:
        _permit(ref,source_allowed)
        store.ref(ref)
    return dict(schema="experience.adopted/prediction-measurement/1",source_ref=resolution,
                source_hash=hashed(b),registration_ref=pid,registration_hash=hashed(reg),
                observation_ref=obs,observation_hash=hashed(ob),source_refs=refs,
                source_class="reported_prediction_measurement",scope="owner_local",
                actor="unassigned",goal="unknown",source_time=b["observed_at"],
                measurement_time=ob["occurred_at"],measurement_observed_at=ob["observed_at"],
                prediction_status=p["status"],actual=p["actual"],started=reg["observed_at"])

def adopt_prediction_measurement(store,b,seq):
    p=b["payload"];source=p["source_ref"]
    require(b["producer"]=="operator" and b["mode"]=="actual"
            and b["branch_id"]==store.control.root and b["causal_refs"]==p["source_refs"]
            and b["event_id"]==events.event_id(store.control.root,"experience.adopted",source)
            and p==prediction_adoption_data(store,source),"prediction_adoption_binding")
    # Same hidden source tag so existing model and candidate guards remain
    # authoritative. Distinct semantic class in signed payload and fixed topic.
    _index_measurement(store.db, b["event_id"], p, seq)


def _index_measurement(db, eid, p, seq):
    steps=[p["registration_ref"],p["observation_ref"],p["source_ref"]]
    db.execute("INSERT INTO episodes VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
               (eid,p["started"],p["source_time"],canonical(steps),
                canonical(["reported_prediction_measurement"]),canonical([]),canonical([]),
                canonical([]),canonical([]),"observer_adopted",seq,"owner_local"))
    for ref in steps:
        db.execute("INSERT INTO episode_steps VALUES(?,?)",(ref,eid))

def _prediction_adopted_row(store,eid,resolution,source_allowed=None):
    _permit(eid,source_allowed)
    p=prediction_adoption_data(store,resolution,source_allowed)
    row=store.db.execute("SELECT * FROM episodes WHERE id=? AND source='observer_adopted' AND access_scope='owner_local'",(eid,)).fetchone()
    require(row and json.loads(row["steps"])==[p["registration_ref"],p["observation_ref"],resolution]
            and json.loads(row["topics"])==["reported_prediction_measurement"],"prediction_adoption_index")
    _,adopted=_verified_native(store,eid,"experience.adopted","operator",source_allowed)
    require(eid==events.event_id(store.control.root,"experience.adopted",resolution)
            and adopted["causal_refs"]==p["source_refs"] and adopted["payload"]==p,"prediction_adoption_index_binding")
    return dict(id=eid,source_ref=resolution,source_class="reported_prediction_measurement",
                registration_ref=p["registration_ref"],measurement_ref=p["observation_ref"],
                source_refs=p["source_refs"],source_time=p["source_time"],scope="owner_local",
                prediction_status=p["prediction_status"],actual=p["actual"],
                measurement_time=p["measurement_time"],measurement_observed_at=p["measurement_observed_at"],
                actor="unassigned",goal="unknown")

def owner_prediction_adoption(store,eid,resolution,source_allowed):
    require(callable(source_allowed),"adoption_current_scope")
    _permit(eid,source_allowed)
    _permit(resolution,source_allowed)
    out=_prediction_adopted_row(store,eid,resolution,source_allowed)
    for ref in [eid,*out["source_refs"]]:
        _permit(ref,source_allowed)
    return out


def episodes(db, q, *, original=None):
    fields(q, [], ["id", "topic", "step", "account", "original"])
    require(not quarantined(db), "identity_quarantined")
    if flag(q.get("original", False)):
        require(original and ("id" in q or "step" in q), "explicit_original")
    clauses, params = ["source!='observer_adopted'"], []
    for k, condition, check in (
        ("id", "id=?", uid),
        ("topic", "? IN (SELECT value FROM json_each(topics))", text),
        ("step", "id IN (SELECT episode FROM episode_steps WHERE step=?)", uid),
        ("account", "? IN (SELECT value FROM json_each(participants))", name)):
        if k in q:
            clauses.append(condition)
            params.append(check(q[k]))
    results = rows(db, "SELECT * FROM episodes WHERE " + (" AND ".join(clauses) or "1") +
                   " ORDER BY seq DESC LIMIT 32", params)
    for e in results:
        _accessible(db, e)
        for k in ("steps", "topics", "participants", "basis", "goals", "linked"):
            e[k] = json.loads(e[k])
        e["later_links"] = [r[0] for r in db.execute(
            "SELECT id FROM episodes WHERE source!='observer_adopted' AND ? IN (SELECT value FROM json_each(linked)) ORDER BY seq",
            (e["id"],))]
        for basis in e["basis"]:
            basis["later"] = rows(db, """
                SELECT revision_ref,ts,json_extract(current,'$.status') AS status FROM revisions
                WHERE atom=? AND seq>(SELECT seq FROM revisions WHERE atom=? AND revision_ref=?)
                ORDER BY seq""", (basis["atom"], basis["atom"], basis["revision"]))
        if q.get("original"):
            e["original"] = []
            for sid in e["steps"]:
                item = original(db, sid)
                source = {k: item[k] for k in ("type", "step_id", "ts", "content", "source") if k in item}
                if len(canonical(source).encode()) > 8192:
                    source.pop("content", None)
                    source["omitted"] = "size"
                e["original"].append(public_data(source))
    return results
