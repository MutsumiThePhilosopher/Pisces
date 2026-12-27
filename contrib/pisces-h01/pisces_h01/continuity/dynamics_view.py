"""Compact per-thread H02 snapshot provenance.

No state mutation, new source authority or effect permission. Dynamic numeric
changes after capture do not invalidate the historical observed snapshot.
"""
from ..codec import Rejected, hashed
from .grounded_motivation import feedback_ref_current
from .journal import parents
from .stage import storage_refused, verified_publication

SCHEMA="pisces.h02-view/1"


class SelfSnapshotChanged(Rejected):
    """A captured self-model claim is no longer current at first presentation."""


class DesktopSnapshotChanged(SelfSnapshotChanged):
    """The captured device capability changed before first presentation."""


def lineage(n):
    # Same verified source history permits normal numeric evolution in a
    # warm prefix. Any changed/revoked/omitted source requires a cold one.
    return hashed([n["id"],n["refs"],n.get("feedback_refs",()),n.get("prediction_refs",())])

def scope_binding(manifest):
    lineage = [part["lineage"] if part["kind"]=="h02_state" else part["hash"]
               for part in manifest.get("included",()) if part["kind"] in ("h02_state", "cwm_review")]
    if "cwm_witnesses" in manifest:
        lineage.append(hashed(manifest["cwm_witnesses"]))
    return lineage

def _desktop_for_thread(desktop, scope, thread):
    if desktop.get("permission_state") != "thread_scoped":
        return desktop
    same_thread = scope == thread
    return dict(desktop, permission_state="current_thread" if same_thread else "other_thread",
                available=desktop["available"] and same_thread)

def self_snapshot(model, thread):
    """Compact capability and resource view for the authorized monolith only."""
    observed = {}
    for metric in ("cpu_affinity", "cgroup_cpu_visible_quota", "cpu_visible_ceiling",
                   "memory_available", "process_as_size", "process_as_limit",
                   "process_as_headroom", "cgroup_memory_current", "cgroup_memory_visible_limit",
                   "cgroup_memory_visible_headroom", "free_bytes", "model_health", "permits_remaining", "energy"):
        if reading := model["metrics"].get(metric):
            observed[metric] = {k: reading[k] for k in ("value", "confidence", "unit")}
    providers = {
        name: {k: lane[k] for k in ("membership", "ownership", "control", "model",
                                  "permit_available", "health")}
        for name, lane in model["profiles"].items()}
    continuity = {k: model["continuity"][k] for k in ("membership", "ownership", "control")}
    instruments = model["actions"].copy()
    instruments["desktop"] = _desktop_for_thread(instruments["desktop"], model["desktop_scope"], thread)
    snapshot = dict(continuity=continuity, components=model["components"], providers=providers,
                    instruments=instruments, device=model["host"], other_subjects=model["other_subjects"],
                    resource_readings=observed, authority=None)
    from .self_model import output_estimate_conflict
    if conflict := output_estimate_conflict(model):
        snapshot["output_estimate_conflict"] = conflict
    return snapshot


def _scoped_action(j, ref):
    event = j.events.get(ref)
    if (not event or event["kind"] != "action.terminal" or event["epoch"] != j.epoch
            or event["grant"] != j.grant or event["boot"] != j.boot or set(event["domains"]) != {"synthetic"}):
        return None
    ident = j.detail(ref)["facts"].get("action")
    row = j.get("action", ident) if ident else None
    return row if row and row.ref == ref and row.data.get("role") == "monolith" else None


def _thread_action(j, event, detail, model, thread, allowed, ref):
    if (not ref or j._domain != "synthetic" or set(allowed) != {"synthetic"}
            or event["boot"] != j.boot or ref not in parents(event, detail)):
        return None
    row = _scoped_action(j, ref)
    return row if row and row.data["thread"] == thread and row.data["fence"] == model["fence"] else None


def storage_refusal_ref(model, thread):
    refusals = model.get("storage_refusals")
    return model.get("storage_refusal") if refusals is None else refusals.get(thread)


def view_lineage(data, node, *, soma_scope=None):
    snapshot = data.get("self_snapshot")
    base = lineage(node)
    if snapshot is not None:
        # Retire warm context when its dependencies or capabilities change.
        stable = {k: v for k, v in snapshot.items() if k != "resource_readings"}
        base = hashed([base, stable])
    return hashed([base, soma_scope]) if soma_scope else base


def _payload(j,ref,thread,allowed,*,include_self=False):
    e=j.events.get(ref)
    if not e or e["kind"]!="runtime.clock" or not set(e["domains"])<=set(allowed):
        return None
    if (e["epoch"],e["grant"])!=(j.epoch,j.grant):
        return None
    detail=j.detail(ref)
    if not detail["facts"].get("h02_dynamics"):
        return None
    matches=[x["data"] for x in detail["changes"] if x["collection"]=="cursor"
             and x["data"].get("schema")=="pisces.dynamics/1"]
    if len(matches)!=1:
        return None
    cursor, = matches
    s=cursor["state"]
    n=next((x for x in s["nodes"] if x["id"]==thread),None)
    if not n:
        return None
    data=dict(schema=SCHEMA,source=ref,thread=thread,observed_at=e["ingested"],
              elapsed_active_s=s["elapsed"],
              scope="historical_estimate_not_permission",
              resource={k:s.get(k) for k in ("load","occupancy","budget_risk","disk_risk")},
              current_thread={k:n.get(k) for k in ("activation","saturation","progress",
                                                   "uncertainty","information_value")})
    model = cursor.get("self_model") if include_self else None
    if include_self:
        if not model or model.get("schema") != "pisces.self-model/1":
            return None
        snapshot = data["self_snapshot"] = self_snapshot(model, thread)
        operation = model.get("latest_operation") or {}
        if operation.get("publication"):
            row = _thread_action(j, e, detail, model, thread, allowed, operation.get("receipt"))
            if row and verified_publication(row.data) == operation["publication"]:
                snapshot["publication"] = dict(operation["publication"], receipt=row.ref)
        publications = model.get("storage_publications")
        old_storage = operation.get("publication_storage") if publications is None else None
        publication_ref = publications.get(thread) if publications is not None else (
            operation.get("receipt") if old_storage else None)
        if row := _thread_action(j, e, detail, model, thread, allowed, publication_ref):
            from .publication_storage import comparison
            storage = comparison(j, row)
            if (storage and (publications is not None or old_storage == storage)
                    and storage["observation"]["intent_ref"] in parents(e, detail)):
                snapshot["publication_storage"] = dict(storage, receipt=row.ref)
        row = _thread_action(j, e, detail, model, thread, allowed, storage_refusal_ref(model, thread))
        if row and storage_refused(row.data):
            snapshot["storage_refusal"] = dict(reason="storage_exhausted", receipt=row.ref)
    return data,n,model,s.get("resource_ref")


def payload(j,ref,thread,allowed,*,include_self=False):
    captured = _payload(j,ref,thread,allowed,include_self=include_self)
    return captured[:2] if captured else None


def _stale_provider_health(g, snapshot, model):
    from .self_model import lane_health

    claims = {name: lane["health"] for name, lane in snapshot.get("providers", {}).items()
              if lane["health"] != "unknown"}
    if not claims:
        return []
    backends = g.grant.backends
    rows = g.ledger.current().values()
    return sorted(name for name, health in claims.items()
                  if name not in backends or lane_health(g, backends[name], rows)
                  != (health, model["profiles"][name].get("health_ref")))


def _mask_provider_health(snapshot, names):
    if type(names) is not list:
        return False
    providers = snapshot.get("providers", {})
    for name in names:
        if type(name) is not str or name not in providers or providers[name]["health"] == "unknown":
            return False
        providers[name]["health"] = "unknown"
    return True


def _stale_permits(g, snapshot, reservation):
    from .self_model import monolith_choices, permit_available

    if not snapshot:
        return []
    ledger = g.ledger.report(before_reservation=reservation)
    count = snapshot.get("resource_readings", {}).get("permits_remaining", {}).get("value")
    stale = ["permits_remaining"] if count is not None and count != ledger["remaining"] else []
    for name, lane in sorted(snapshot.get("providers", {}).items()):
        claim = lane["permit_available"]
        if claim is None:
            continue
        if name not in ledger["providers"]:
            stale.append(name)
            continue
        choices = monolith_choices(g, name)
        if claim != permit_available(g, name, ledger, choices, before_reservation=reservation):
            stale.append(name)
    return stale


def _mask_permits(snapshot, names):
    if type(names) is not list:
        return False
    providers = snapshot.get("providers", {})
    readings = snapshot.get("resource_readings", {})
    for name in names:
        if name == "permits_remaining" and readings.get(name, {}).get("value") is not None:
            readings[name] = dict(readings[name], value=None, confidence="unknown")
        elif type(name) is str and name in providers and providers[name]["permit_available"] is not None:
            providers[name]["permit_available"] = None
        else:
            return False
    return True


def _stale_shell(g, snapshot):
    from .self_model import local_shell_capability

    shell = snapshot.get("instruments", {}).get("local_shell")
    return bool(shell and shell["available"] is not None and shell != local_shell_capability(g))


def _mask_shell(snapshot):
    instruments = snapshot.get("instruments", {})
    shell = instruments.get("local_shell")
    if not shell or shell["available"] is None:
        return False
    instruments["local_shell"] = dict(shell, control="unknown", available=None)
    return True


def _stale_budget(g, data, reservation=None):
    risk = data["resource"]["budget_risk"]
    return risk is not None and risk != g.ledger.budget_risk(before_reservation=reservation)


def _soma_fields(data, model):
    if not model or not model.get("sample"):
        return []
    readings = data.get("self_snapshot", {}).get("resource_readings", {})
    return sorted(name for name, value in readings.items()
                  if value["value"] is not None and model["metrics"][name]["source"] == model["sample"])


def _soma_scope(data, model):
    host = _soma_fields(data, model)
    disk = data["resource"]["disk_risk"] is not None
    return [host, disk] if host or disk else None


def _stale_soma(g, data, model, disk_ref, *, before_dispatch=False):
    from .dynamics_soma import read_current

    scope = _soma_scope(data, model)
    if scope is None:
        return []
    host, disk = scope
    j = g.j
    owner = (j.boot, j.epoch, j.grant) if g.dynamics.opening else None
    current = read_current(j, owner=owner, laboratory=bool(host) and g.cfg.self_lab)
    ref = current["id"] if current else None
    stale = []
    if host and ref != model["sample"]:
        stale.append("host")
    if disk and (not disk_ref or ref != disk_ref or current["simulated"]):
        stale.append("disk")
    if stale and before_dispatch and current and model and not g.cfg.self_no_broadcast:
        from .self_model import CGROUP_MARGIN, sample_current

        # An already booked view can keep the historical readings that
        # accompany corroborated workspace advice. Both samples must be fresh.
        need = model.get("demand")
        if need in ("storage_margin", CGROUP_MARGIN) and sample_current(g, model["sample"], continuing_need=need):
            return [kind for kind in stale if kind == "disk" and disk_ref != model["sample"]]
    return stale


def _mask_soma(data, model, names):
    if type(names) is not list:
        return False
    for name in names:
        if name == "host" and (fields := _soma_fields(data, model)):
            readings = data["self_snapshot"]["resource_readings"]
            for field in fields:
                readings[field] = dict(readings[field], value=None, confidence="unknown")
        elif name == "disk" and data["resource"]["disk_risk"] is not None:
            data["resource"]["disk_risk"] = None
        else:
            return False
    return True


def live(g,part,thread,allowed,*,before_dispatch=False,reservation=None):
    refs=part.get("refs",())
    if len(refs)!=1 or part.get("thread")!=thread:
        return False
    try:
        include_self = part.get("self_snapshot") is True
        if include_self and not g.cfg.self_model:
            return False
        x=_payload(g.j,refs[0],thread,allowed,include_self=include_self)
        if not x:return False
        data,n,model,disk_ref=x
        snapshot = data.get("self_snapshot", {})
        if not _mask_provider_health(snapshot, part.get("provider_health_omitted", [])):
            return False
        if not _mask_permits(snapshot, part.get("permit_view_omitted", [])):
            return False
        if part.get("local_shell_omitted") is True and not _mask_shell(snapshot):
            return False
        if part.get("desktop_omitted") is True and not snapshot.get("instruments", {}).pop("desktop", None):
            return False
        if not _mask_soma(data, model, part.get("soma_omitted", [])):
            return False
        if part.get("budget_risk_omitted") is True:
            if data["resource"]["budget_risk"] is None:
                return False
            data["resource"]["budget_risk"] = None
        for key in ("publication_storage", "storage_refusal", "output_estimate_conflict"):
            if part.get(f"{key}_omitted") is True and not snapshot.pop(key, None):
                return False
        scope = _soma_scope(data, model) if part.get("soma_bound") is True else None
        if (hashed(data)!=part.get("hash") or view_lineage(data,n,soma_scope=scope)!=part.get("lineage")
                or not g.image_cognition.fresh_refs(n["refs"],allowed)):
            return False
        for key in ("publication", "publication_storage", "storage_refusal"):
            if not (proof := snapshot.get(key)):
                continue
            row = _scoped_action(g.j, proof["receipt"])
            if (not row or g.draining or g.controls.status("monolith")
                    or row.data["fence"] != g.controls.fence("monolith")):
                return False
        if any(not feedback_ref_current(g.j,r,allowed) for r in n.get("feedback_refs",())):
            return False
        if n.get("prediction_refs"):
            from .dynamics_prediction import current
            if not current(g.j,n["prediction_refs"]):return False
    except (ValueError,KeyError,TypeError):
        return False
    if before_dispatch and _stale_soma(g, data, model, disk_ref, before_dispatch=True):
        raise SelfSnapshotChanged("host_measurement_changed")
    if before_dispatch and _stale_budget(g, data, reservation):
        raise SelfSnapshotChanged("budget_risk_changed")
    if include_self and before_dispatch:
        from .self_model import desktop_capability, output_conflict_current, storage_publication_current, storage_refusal_active
        if _stale_provider_health(g, snapshot, model):
            raise SelfSnapshotChanged("provider_health_changed")
        if _stale_permits(g, snapshot, reservation):
            raise SelfSnapshotChanged("permit_view_changed")
        if _stale_shell(g, snapshot):
            raise SelfSnapshotChanged("local_shell_changed")
        if (conflict := snapshot.get("output_estimate_conflict")) and not output_conflict_current(g, model, conflict):
            raise SelfSnapshotChanged("output_estimate_changed")
        if (proof := snapshot.get("storage_refusal")) and not storage_refusal_active(g, thread, proof["receipt"]):
            raise SelfSnapshotChanged("storage_refusal_changed")
        if (proof := snapshot.get("publication_storage")) and not storage_publication_current(g, thread, proof["receipt"]):
            raise SelfSnapshotChanged("storage_publication_superseded")
        if claimed := snapshot["instruments"].get("desktop"):
            desktop, scope = desktop_capability(g)
            if claimed != _desktop_for_thread(desktop, scope, thread):
                raise DesktopSnapshotChanged("desktop_snapshot_changed")
    return True

def present(g,thread,allowed,*,include_self=False):
    if not g.dynamics or g.dynamics.degraded:
        return None
    if set(allowed)!={"synthetic"} and not (g.grant.research_inbox
            and g.j._domain=="private" and set(allowed)==set(g.grant.profiles[0].domains)):
        return None
    row=g.j.get("cursor",g.dynamics.id)
    if not row:return None
    include_self = include_self and g.cfg.self_model and bool(row.data.get("self_model"))
    x=_payload(g.j,row.ref,thread,allowed,include_self=include_self)
    if not x:return None
    data,n,model,disk_ref=x
    snapshot = data.get("self_snapshot", {})
    omit_desktop = False
    if include_self:
        from .self_model import desktop_capability

        desktop, desktop_scope = desktop_capability(g)
        omit_desktop = (desktop != model["actions"]["desktop"] or desktop_scope != model.get("desktop_scope"))
        if omit_desktop:
            # Await a signed device sample while retaining unrelated H02 evidence.
            del snapshot["instruments"]["desktop"]
    omitted_health = _stale_provider_health(g, snapshot, model)
    _mask_provider_health(snapshot, omitted_health)
    omitted_permits = _stale_permits(g, snapshot, None)
    _mask_permits(snapshot, omitted_permits)
    omit_shell = _stale_shell(g, snapshot)
    if omit_shell:
        _mask_shell(snapshot)
    omitted_soma = _stale_soma(g, data, model, disk_ref)
    _mask_soma(data, model, omitted_soma)
    omit_budget = _stale_budget(g, data)
    if omit_budget:
        data["resource"]["budget_risk"] = None
    omit_conflict = False
    if conflict := snapshot.get("output_estimate_conflict"):
        from .self_model import output_conflict_current
        if omit_conflict := not output_conflict_current(g, model, conflict):
            del snapshot["output_estimate_conflict"]
    omit_refusal = False
    if proof := snapshot.get("storage_refusal"):
        from .self_model import storage_refusal_active
        if omit_refusal := not storage_refusal_active(g, thread, proof["receipt"]):
            del snapshot["storage_refusal"]
    omit_publication = False
    if proof := snapshot.get("publication_storage"):
        from .self_model import storage_publication_current
        if omit_publication := not storage_publication_current(g, thread, proof["receipt"]):
            del snapshot["publication_storage"]
    scope = _soma_scope(data, model)
    part=dict(kind="h02_state",thread=thread,refs=[row.ref],hash=hashed(data),
              lineage=view_lineage(data,n,soma_scope=scope),domains=list(row.domains))
    if include_self:
        part["self_snapshot"] = True
    if omitted_health:
        part["provider_health_omitted"] = omitted_health
    if omitted_permits:
        part["permit_view_omitted"] = omitted_permits
    if omit_shell:
        part["local_shell_omitted"] = True
    if omit_desktop:
        part["desktop_omitted"] = True
    if scope:
        part["soma_bound"] = True
    if omitted_soma:
        part["soma_omitted"] = omitted_soma
    if omit_budget:
        part["budget_risk_omitted"] = True
    if omit_conflict:
        part["output_estimate_conflict_omitted"] = True
    if omit_refusal:
        part["storage_refusal_omitted"] = True
    if omit_publication:
        part["publication_storage_omitted"] = True
    try:
        return (data,part) if live(g,part,thread,allowed,before_dispatch=True) else None
    except SelfSnapshotChanged:
        return None
