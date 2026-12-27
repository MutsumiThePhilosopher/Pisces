"""Bounded self assessment derived inside H02 from the existing Journal and Soma."""
from itertools import islice
from statistics import median

from .. import soma
from ..adapter import Adapter
from ..codec import Rejected, hashed, key
from ..runtime import reading
from ..store import References
from .dynamics_soma import latest, observed_references
from .journal import parents
from .stage import storage_refused, verified_publication

SCHEMA = "pisces.self-model/1"
KIND = "common_self_regulation"
HIGH_OUTPUT_FRACTION = .75
CGROUP_HEADROOM = "cgroup_memory_visible_headroom"
CGROUP_MARGIN = "cgroup_memory_exhausted"
METRICS = {
    "cpu_affinity": ("process.sched_getaffinity", "measured", "logical_cpus"),
    "cgroup_cpu_visible_quota": ("linux.cgroup2.visible.cpu.max", "estimated", "millicpus"),
    "cpu_visible_ceiling": ("process.visible_cpu_ceiling", "estimated", "millicpus"),
    "cgroup_cpu_usage": ("linux.cgroup2.cpu.stat.usage_usec", "measured", "cgroup_leaf_cpu_microseconds"),
    "cgroup_cpu_throttled_periods": ("linux.cgroup2.cpu.stat.nr_throttled", "measured", "cgroup_leaf_periods"),
    "memory_available": ("os.available_pages", "estimated", "host_bytes"),
    "process_as_size": ("linux.proc.statm", "measured", "sampler_virtual_bytes"),
    "process_as_limit": ("posix.rlimit_as.soft", "measured", "sampler_virtual_bytes"),
    "process_as_headroom": ("process.as_headroom", "estimated", "sampler_virtual_bytes"),
    "cgroup_memory_current": ("linux.cgroup2.memory.current", "measured", "cgroup_leaf_bytes"),
    "cgroup_memory_visible_limit": ("linux.cgroup2.visible.memory.max", "measured", "visible_cgroup_limit_bytes"),
    "cgroup_memory_visible_headroom": ("linux.cgroup2.visible.memory_headroom", "estimated", "visible_cgroup_headroom_bytes"),
    "load_one_minute": ("os.loadavg", "measured", "host_load"),
    "free_bytes": ("statvfs", "measured", "work_filesystem_bytes"),
    "running": ("thinkers.step_pids", "measured", "local_steps"),
    "queue_depth": ("thinkers.pending", "measured", "local_items"),
    "faults": ("projection.validation", "measured", "projection_faults"),
}


def observation(value=None, source=None, confidence="unknown", unit=None):
    return dict(value=value, source=source, confidence=confidence, unit=unit)


def monolith_choices(gate, provider):
    """Read configured choices only when the signed lease admits model requests."""
    if gate.cfg.h02_local_only:
        return None
    try:
        return gate.grant.choices(provider, "monolith")
    except Rejected:
        return None


def forecast_output(gate, profile, choices, rows):
    """Comparable prior measurements, each rooted in a fully settled receipt."""
    j = gate.j
    fence = gate.controls.fence("monolith")
    sources = []
    for row in rows if not gate.cfg.self_no_feedback else ():
        unit = row.data
        receipt = unit.get("receipt") or {}
        reported = (receipt.get("usage") or {}).get("out_tok")
        event = j.events[row.ref]
        if (event["kind"] == "compute.terminal" and event["grant"] == j.grant
                and event["epoch"] == j.epoch and event["boot"] == j.boot
                and set(row.domains) <= set(profile.domains)
                and unit.get("role") == "monolith" and unit.get("fence") == fence
                and unit.get("provider") == profile.provider and unit.get("mode") == profile.mode
                and receipt.get("model") == profile.model and unit.get("state") == "completed"
                and unit.get("accounting") == "known" and unit.get("presented") is not None
                and receipt.get("state") == "completed" and receipt.get("remote_end") is True
                and receipt.get("harness_end") is True and receipt.get("retries") == 0
                and unit.get("effort") == choices["effort"] and unit.get("receive") == choices["receive"]
                and type(reported) is int and 0 <= reported <= choices["receive"]):
            sources.append((event["seq"], row.ref, reported))
    sources = sorted(sources, reverse=True)[:4]
    ceiling = choices["receive"]
    midpoint = median([x[2] for x in sources]) if sources else ceiling / 2
    return dict(confidence="estimated", basis="closed_receipts" if sources else "half_approved_bound",
                point=midpoint, upper=ceiling, refs=[x[1] for x in sources])


def forecast_money(profile, choices, lane, output, units_by_ref):
    """Keep authorized reservation headroom distinct from the next charge estimate."""
    if profile.cost_cap is None:
        return None
    hold = profile.price(profile.max_input, choices["receive"])
    remaining = profile.cost_cap - lane["committed"]
    charges = [units_by_ref[ref]["amount"] for ref in output["refs"]
               if type(units_by_ref[ref].get("amount")) is int]
    point = median(charges) if charges else None
    return dict(currency=profile.tariff.partition(".")[0], remaining=remaining, next_hold=hold,
                after_peak_hold=remaining-hold, provider_debit=None,
                projected_charge=point, after_projected_charge=remaining-point if point is not None else None)


def _output_demand(estimate, recent):
    if not estimate or estimate["basis"] != "closed_receipts":
        return None
    threshold = HIGH_OUTPUT_FRACTION * estimate["upper"]
    if estimate["point"] < threshold:
        return None
    return "output_estimate_conflict" if recent < threshold else "observed_high_output_cost"


def _current_output(g, primary):
    """Get the current estimate and newest comparable signed observation."""
    if primary != g.grant.primary:
        return None
    choices = monolith_choices(g, primary)
    if choices is None:
        return None
    rows = g.ledger.current().values()
    estimate = forecast_output(g, g.grant.backends[primary], choices, rows)
    if not estimate["refs"]:
        return None
    latest = next(row for row in rows if row.ref == estimate["refs"][0])
    return estimate, latest.data["receipt"]["usage"]["out_tok"]


def _output_advisory_current(g, data):
    """Recheck an optional scheduling decision after a same-permit settlement."""
    preview = _current_output(g, data["primary"])
    return bool(preview and _output_demand(*preview) == data["demand"])


def lane_health(g, profile, rows):
    """Report the latest closed current-lane fact, within one freshness window."""
    j = g.j
    fence = g.controls.fence("monolith")
    current = None
    for row in rows:
        event = j.events[row.ref]
        unit = row.data
        receipt = unit.get("receipt") or {}
        if (event["kind"] != "compute.terminal" or event["grant"] != j.grant
                or event["epoch"] != j.epoch or event["boot"] != j.boot
                or set(row.domains) != {j._domain} or unit.get("provider") != profile.provider
                or unit.get("mode") != profile.mode or receipt.get("model") != profile.model
                or unit.get("fence") != fence or unit.get("role") != "monolith"
                or unit.get("state") not in ("completed", "failed", "rejected")
                or unit.get("accounting") != "known" or not receipt.get("remote_end")
                or not receipt.get("harness_end")):
            continue
        if not current or event["seq"] > current[0]["seq"]:
            current = event, row
    if current is None:
        return "unknown", None
    event, row = current
    elapsed = int((j.monotonic() - j.zero) * 1000)
    # Validate the newest fact after ordering by the Journal. A clock
    # correction can make that fact uncertain without reviving older advice.
    if (not 0 <= j.clock() - event["ingested"] <= g.cfg.fresh_ms
            or not 0 <= elapsed - event["elapsed_ms"] <= g.cfg.fresh_ms):
        return "unknown", None
    unit = row.data
    if unit["state"] == "completed":
        return "recent_completed_request", row.ref
    reason = unit["receipt"].get("reason")
    unavailable = reason == "provider_unavailable"
    if reason == "incomplete_insufficient_system_resource":
        from .native import terminal_refusal

        # Only a presented and fully metered capacity refusal is health evidence.
        unavailable = terminal_refusal(unit)
    return ("reported_unavailable" if unavailable else "recent_closed_failure"), row.ref


def _provider_advisory_current(g, data):
    if data["demand"] != "provider_unavailable":
        return True
    primary = g.grant.primary
    if data["primary"] != primary:
        return False
    ref = data["profiles"][primary]["health_ref"]
    # Recheck receipt age and supersession before the next H02 tick.
    return lane_health(g, g.grant.backends[primary], g.ledger.current().values()) == ("reported_unavailable", ref)


def desktop_capability(g):
    """Observe the device binding and permit independently of its health."""
    host = getattr(g, "self_model_host", None)
    device = host.desktop_bridge if host and not host.closed and host.pin else None
    if device is None:
        return dict(membership="device", ownership="unknown", control="unavailable",
                    attachment="detached", permission_state="none", available=False), None
    allowed = device.observed_authority()
    if allowed is None:
        permission = "unknown"
    else:
        permission = "thread_scoped" if allowed else "none"
    return dict(membership="device", ownership="unknown", control="permit_scoped",
                attachment="attached", permission_state=permission, generation=device.generation,
                available=allowed is True and device.fault is None), device.permit.thread


def local_shell_capability(g):
    host = getattr(g, "self_model_host", None)
    attached = bool(host and not host.closed and host.pin)
    return dict(membership="tool", ownership="unknown",
                control="scoped_broker" if attached else "unavailable",
                available=attached and g.controls.status("monolith") is None)


def permit_available(gate, name, ledger, choices, *, before_reservation=None):
    """Check the current permit, peak quote and cadence of a supported monolith choice."""
    profile = gate.grant.backends[name]
    lane = ledger["providers"][name]
    if (choices is None or lane["left"] <= 0 or ledger["remaining"] <= 0 or ledger["pending"]
            or "monolith" not in gate.grant.enabled_roles(name)):
        return False
    headroom = (profile.cost_cap is None
                or lane["committed"] + profile.price(profile.max_input, choices["receive"]) <= profile.cost_cap)
    return headroom and gate.ledger.rate_ready(name, before_reservation=before_reservation)


def storage_refusal_current(j, event):
    limit = 2 * j.control.cfg["sample_interval_seconds"] * 1000
    elapsed = int((j.monotonic() - j.zero) * 1000)
    return (0 <= j.clock() - event["ingested"] <= limit
            and 0 <= elapsed - event["elapsed_ms"] <= limit)


def assess(g, opening, occupancy):
    j = g.j
    marker = (j.boot, j.epoch, j.grant)
    x = latest(j, owner=marker, laboratory=g.cfg.self_lab)
    readings = x["readings"] if x else {}
    metrics = {}
    for name, (sensor, confidence, unit) in METRICS.items():
        raw = readings.get(name, {})
        if raw.get("sensor") == sensor and type(raw.get("value")) in (float, int):
            metrics[name] = observation(raw["value"], x["id"], confidence, unit)
        elif raw.get("sensor") == "simulation" and g.cfg.self_lab:
            metrics[name] = observation(raw["value"], x["id"], "simulated", unit)
        else:
            metrics[name] = observation(unit=unit)
    health = readings.get("model", {})
    interval = 2 * j.control.cfg["sample_interval_seconds"] * 1000
    metrics["model_health"] = (
        observation(health["value"], x["id"], "measured")
        if health.get("sensor") == "llm.health" and type(health.get("at")) is int
        and 0 <= j.clock() - health["at"] <= interval else observation())
    metrics["energy"] = observation(unit="joules")
    metrics["occupancy"] = observation(occupancy, "h02.service", "estimated") if occupancy is not None else observation()
    ledger = g.ledger.report()
    budget = j.get("grant", g.grant.id)
    metrics["permits_remaining"] = observation(ledger["remaining"], budget.ref if budget else opening,
                                               "measured", "permits")
    roots = [opening, *([x["id"]] if x else []), *([budget.ref] if budget else [])]
    profiles = {}
    rows = tuple(g.ledger.current().values())
    units_by_ref = {row.ref: row.data for row in rows}
    for name, profile in g.grant.backends.items():
        lane = ledger["providers"][name]
        health, health_ref = lane_health(g, profile, rows)
        if health_ref:
            roots.append(health_ref)
        route = dict(membership="external_service", ownership="unknown",
                     control="request_only", model=profile.model, mode=profile.mode,
                     health=health, health_ref=health_ref, committed=lane["committed"],
                     latest_comparable_output=observation(unit="tokens"))
        choices = monolith_choices(g, name)
        if choices is None:
            route["output_tokens"] = None
        else:
            estimate = forecast_output(g, profile, choices, rows)
            route["output_tokens"] = estimate
            if money := forecast_money(profile, choices, lane, estimate, units_by_ref):
                route["money"] = money
            roots.extend(estimate["refs"])
            if estimate["refs"]:
                ref = estimate["refs"][0]
                amount = units_by_ref[ref]["receipt"]["usage"]["out_tok"]
                route["latest_comparable_output"] = observation(amount, ref, "measured", "tokens")
        route["permit_available"] = permit_available(g, name, ledger, choices)
        profiles[name] = route

    operation = recent_operation(g)
    if operation:
        roots.append(operation["receipt"])
        roots.extend(operation["effect"].get("refs", ()))
        if storage := operation.get("publication_storage"):
            roots.append(storage["observation"]["intent_ref"])
    storage_refusals, storage_publications = {}, {}
    if j._domain == "synthetic":
        from .publication_storage import comparison
        seen_threads = set()
        for row, active_refusal in _recent_storage_actions(g):
            thread = row.data["thread"]
            if active_refusal:
                storage_refusals.setdefault(thread, row.ref)
            if not g.cfg.self_no_feedback and thread not in seen_threads:
                seen_threads.add(thread)
                if storage := comparison(j, row):
                    storage_publications[thread] = row.ref
                    roots.extend((row.ref, storage["observation"]["intent_ref"]))
        roots.extend(storage_refusals.values())

    desktop, desktop_scope = desktop_capability(g)
    actions = dict(local_shell=local_shell_capability(g), desktop=desktop)
    disk = metrics["free_bytes"]["value"]
    left = ledger["remaining"]
    primary_lane = profiles[g.grant.primary]
    primary = primary_lane["output_tokens"]
    money = primary_lane.get("money")
    if disk is not None and disk <= 4 * j.control.cfg["disk_floor_bytes"]:
        demand = "storage_margin"
    elif primary_lane["health"] == "reported_unavailable":
        demand = "provider_unavailable"
    elif (money and primary_lane["permit_available"] and money["after_projected_charge"] is not None
          and money["after_projected_charge"] < money["next_hold"]):
        demand = "money_margin"
    elif metrics[CGROUP_HEADROOM]["value"] == 0:
        demand = CGROUP_MARGIN
    elif left == 1 and not g.cfg.h02_local_only:
        demand = "permit_margin"
    elif left <= 3:
        # A contrary settled measurement weakens the immediate scheduling
        # recommendation, while the median and its sources remain intact.
        demand = _output_demand(primary, primary_lane["latest_comparable_output"]["value"])
    else:
        demand = None
    model = dict(schema=SCHEMA, metrics=metrics, profiles=profiles,
                 sensors={"native_observer":"scoped_local", "external_reports":"requires_cwm_sources"},
                 actions=actions, desktop_scope=desktop_scope,
                 latest_operation=operation, continuity=dict(membership="persistent_state", identity=j.control.root,
                   source=opening, ownership="unknown", control="single_journal"),
                 components={"h01":"functional", "h02":"functional", "h03":"functional",
                             "cwm":"owner_bound" if g.cwm else "no_private_owner"},
                 host=dict(membership="device", ownership="unknown", control="scoped_runtime"),
                 primary=g.grant.primary,
                 other_subjects=dict(membership="external_subject", ownership="not_applicable",
                                     control="none", available=None),
                 fence=g.controls.fence("monolith"), sample=x["id"] if x else None,
                 next_call_permits=max(0, left - 1) if left and not g.cfg.h02_local_only else None, demand=demand)
    if j._domain == "synthetic":
        model["storage_publications"] = storage_publications
    if storage_refusals:
        model["storage_refusals"] = storage_refusals
    return model, list(dict.fromkeys(roots))


def sample_current(g, ref, *, continuing_need=None):
    # This also runs at packet presentation, where only a read-only fence is safe.
    j = g.j
    now = j.clock()
    elapsed = soma.monotonic_ms()
    owner = j.boot, j.epoch, j.grant
    with reading(j.control) as db:
        source = References(Adapter(j.control), db)
        current = observed_references(source, now, owner=owner, laboratory=g.cfg.self_lab, elapsed=elapsed)
        if current is None:
            return False
        if current["id"] == ref:
            return True
        if continuing_need is None or current["simulated"]:
            return False
        # A newer same-owner observation can corroborate the signed advice.
        prior = observed_references(source, now, owner=owner, sample_ref=ref, elapsed=elapsed)
        if prior is None or current["ts"] < prior["ts"]:
            return False
        metric = CGROUP_HEADROOM if continuing_need == CGROUP_MARGIN else "free_bytes"
        previous_metric = prior["readings"].get(metric, {})
        observed_metric = current["readings"].get(metric, {})
        value = observed_metric.get("value")
        previous = previous_metric.get("value")
        if metric == CGROUP_HEADROOM:
            return (previous_metric.get("sensor") == observed_metric.get("sensor") == METRICS[CGROUP_HEADROOM][0]
                    and type(previous) is int and type(value) is int and previous == value == 0)
        floor = j.control.cfg["disk_floor_bytes"]
        return (observed_metric.get("sensor") == "statvfs" and type(previous) is int
                and type(value) is int and floor < previous <= 4 * floor and floor < value <= 4 * floor)


def sampled_notice(item):
    return item["kind"] == KIND and item["data"].get("need") in ("storage_margin", CGROUP_MARGIN)


def sampled_notice_current(g, item):
    """Check the measured source of an unconsumed disk or cgroup advisory."""
    return not sampled_notice(item) or sample_current(
        g, item["data"]["sample"], continuing_need=item["data"]["need"])


def output_notice(item):
    return item["kind"] == KIND and item["data"].get("need") in (
        "observed_high_output_cost", "output_estimate_conflict")


def provider_notice(item):
    return item["kind"] == KIND and item["data"].get("need") == "provider_unavailable"


def output_notice_current(g, item):
    """Use exact figures for presentation without changing optional scheduling."""
    if not output_notice(item):
        return True
    body = item["data"]
    preview = _current_output(g, g.grant.primary)
    if not preview or _output_demand(*preview) != body["need"]:
        return False
    expected = _output_conflict_summary(*preview)
    return (body["estimated_output_tokens"] == expected["estimated_output_tokens"]
            and (body["need"] != "output_estimate_conflict"
                 or body["recent_output_tokens"] == expected["recent_output_tokens"]))


def _current(g):
    j = g.j
    if (not g.cfg.self_model or g.cfg.self_no_broadcast or not g.dynamics
            or g.dynamics.degraded or g.draining or g.controls.status("monolith")):
        return None
    row = j.get("cursor", g.dynamics.id)
    data = row.data.get("self_model") if row else None
    if (not data or data.get("schema") != SCHEMA or not data["demand"]
            or tuple(row.data["owner"]) != (j.boot, j.epoch, j.grant)
            or set(row.domains) != {j._domain} or data["fence"] != g.controls.fence("monolith")
            or data["metrics"]["permits_remaining"]["value"] != g.ledger.remaining()
            or not _provider_advisory_current(g, data)):
        return None
    if data["demand"] in ("storage_margin", CGROUP_MARGIN) and not sample_current(g, data["sample"]):
        return None
    if (data["demand"] in ("observed_high_output_cost", "output_estimate_conflict")
            and not _output_advisory_current(g, data)):
        return None
    if data["demand"] == "money_margin":
        # A terminal can settle without changing the permit count. Check the
        # current reservation total before deferring any optional operation.
        ledger = g.ledger.report()
        primary = data["primary"]
        if ledger["pending"] or ledger["providers"][primary]["committed"] != data["profiles"][primary]["committed"]:
            return None
    return row


def _output_conflict_summary(estimate, recent):
    return dict(estimated_output_tokens=dict(point=estimate["point"], upper=estimate["upper"]),
                recent_output_tokens=recent)


def output_estimate_conflict(data):
    if data["demand"] != "output_estimate_conflict":
        return None
    lane = data["profiles"][data["primary"]]
    return _output_conflict_summary(lane["output_tokens"], lane["latest_comparable_output"]["value"])


def output_conflict_current(g, data, captured):
    """Ordinary input carries exact figures, so a matching need alone is insufficient."""
    preview = _current_output(g, data["primary"])
    return bool(preview and _output_demand(*preview) == "output_estimate_conflict"
                and _output_conflict_summary(*preview) == captured)


def _notice(data):
    notice = dict(need=data["demand"], proposal="defer_optional_exploration",
                  observed_remaining=data["metrics"]["permits_remaining"]["value"],
                  forecast_after_one_admission=data["next_call_permits"])
    if data["demand"] == "storage_margin":
        notice["sample"] = data["sample"]
    if data["demand"] == CGROUP_MARGIN:
        headroom = data["metrics"][CGROUP_HEADROOM]
        notice.update(sample=data["sample"], visible_cgroup_headroom_bytes=headroom["value"],
                      headroom_confidence=headroom["confidence"])
    if data["demand"] == "provider_unavailable":
        notice["proposal"] = "prefer_feasible_fresh_lane"
        notice["provider"] = data["primary"]
    if data["demand"] == "observed_high_output_cost":
        estimate = data["profiles"][data["primary"]]["output_tokens"]
        notice["estimated_output_tokens"] = dict(point=estimate["point"], upper=estimate["upper"])
    if conflict := output_estimate_conflict(data):
        notice.update(conflict, proposal="review_output_estimate")
    return notice


def refresh_money_advice(g):
    """Let a completed ledger change refresh the existing H02 money observation."""
    if not g.cfg.self_model or g.cfg.self_no_broadcast or not g.dynamics:
        return
    j = g.j
    with j._mutex:
        row = j.get("cursor", g.dynamics.id)
        data = row.data.get("self_model") if row else None
        if (not data or data.get("demand") != "money_margin"
                or tuple(row.data["owner"]) != (j.boot, j.epoch, j.grant)):
            return
        ledger = g.ledger.report()
        primary = g.grant.primary
        if not ledger["pending"] and (
                ledger["remaining"] != data["metrics"]["permits_remaining"]["value"]
                or ledger["providers"][primary]["committed"] != data["profiles"][primary]["committed"]):
            g.dynamics.tick("unknown")


def nominations(board, now):
    from .workspace import optional
    g = board.g
    refresh_money_advice(g)
    row = _current(g)
    if row is None:
        return []
    target = key("self-model", g.j.control.root)
    ident = key("common-native", KIND, target)
    prior = g.j.get("workspace", ident)
    # Keep a still current election coordinate through unchanged H02 ticks.
    if board.alive(prior, ident) and _matches(row, prior):
        source = prior.data["content"]["refs"][0]
    else:
        source = row.ref
    data = row.data["self_model"]
    # An estimate contradicted by its newest receipt still competes for space,
    # at a rank below an eligible grounded reflection.
    priority = .50 if data["demand"] == "output_estimate_conflict" else .92
    candidate = optional(KIND, _notice(data), [source], g.j.events[source]["ingested"], priority)
    candidate.update(id=ident, target=target, expires_at=now+g.cfg.fresh_ms)
    return [candidate]


def current(board, item, *, check_sample=True):
    """Validate the signed advisory at publication, independently of permit spend."""
    g = board.g
    if (not g.cfg.self_model or g.cfg.self_no_broadcast or not g.dynamics
            or g.controls.status("monolith") or len(item["refs"]) != 1
            or item["target"] != key("self-model", g.j.control.root)):
        return False
    ref, = item["refs"]
    j = g.j
    event = j.events.get(ref)
    if (not event or event["kind"] != "runtime.clock" or event["epoch"] != j.epoch
            or event["boot"] != j.boot or event["grant"] != j.grant
            or set(event["domains"]) != {j._domain}):
        return False
    evidence = next((c["data"] for c in j.detail(ref)["changes"]
                     if c["collection"] == "cursor" and c["id"] == g.dynamics.id
                     and "self_model" in c["data"]), None)
    if not evidence:
        return False
    data = evidence["self_model"]
    return (data["schema"] == SCHEMA and data["demand"] is not None
            and data["fence"] == g.controls.fence("monolith") and item["data"] == _notice(data)
            and (not check_sample or (sampled_notice_current(g, item) and _provider_advisory_current(g, data))))


def _matches(row, candidate):
    # An immutable prompt advisory can survive its own reservation. An
    # actual regulator choice must still match the freshly sampled need.
    return candidate.data["content"]["data"] == _notice(row.data["self_model"])


def elected_regulation(board):
    """Read the current H03 winner. This can only withhold optional launches."""
    if not board.g.cfg.self_model or board.g.cfg.self_no_broadcast:
        return None
    with board.j._mutex:
        current_need = _current(board.g)
        if current_need is None:
            return None
        selected = board.j.get("cursor", "board")
        for ident in selected.data["selected"] if selected else ():
            candidate = board.j.get("workspace", ident)
            if (candidate and candidate.data["content"]["kind"] == KIND
                    and _matches(current_need, candidate) and board.alive(candidate, ident)):
                return candidate
    return None


def recovery_lane(g, choices):
    """Offer a feasible alternate for fresh work at the existing admission boundary."""
    selected = elected_regulation(g.compiler.workspace)
    if not selected or selected.data["content"]["data"]["need"] != "provider_unavailable":
        return None
    primary = g.grant.primary
    health, ref = lane_health(g, g.grant.backends[primary], g.ledger.current().values())
    if health != "reported_unavailable":
        return None
    alternate = next((name for name, _ in choices if name != primary), None)
    if alternate:
        g.j.emit("runtime.clock", refs=[selected.ref, ref],
                 facts=dict(self_regulation="prefer_fresh_lane", provider=alternate, unavailable=primary))
    return alternate


def _recent_actions(g):
    """Inspect a bounded tail of the current owner's existing action journal."""
    j = g.j
    for ref in islice(reversed(j.order), 64):
        event = j.events[ref]
        if (event["kind"] != "action.terminal" or event["epoch"] != j.epoch
                or event["boot"] != j.boot or event["grant"] != j.grant):
            continue
        if set(event["domains"]) != {j._domain}:
            continue
        ident = j.detail(ref)["facts"].get("action")
        row = j.get("action", ident) if ident else None
        if (not row or row.ref != ref or row.data.get("role") != "monolith"
                or row.data.get("fence") != g.controls.fence("monolith")):
            continue
        unit = j.get("unit", row.data["request"])
        if not unit or unit.data.get("fence") != row.data["fence"]:
            continue
        yield event, row


def _recent_storage_actions(g):
    """A complete retry retires earlier refusals for that same task and plan."""
    published = set()
    for event, row in _recent_actions(g):
        action = row.data
        thread = action["thread"]
        active_refusal = False
        if storage_refused(action):
            plan = (action.get("storage_forecast") or {}).get("publication")
            active_refusal = storage_refusal_current(g.j, event) and (thread, plan) not in published
        elif len(action.get("published") or ()) == 1 and verified_publication(action):
            published.add((thread, hashed(action["published"])))
        yield row, active_refusal


def storage_refusal_active(g, thread, receipt):
    return any(active and row.ref == receipt and row.data["thread"] == thread
               for row, active in _recent_storage_actions(g))


def storage_publication_current(g, thread, ref):
    """Only the newest bounded terminal of the same task can carry feedback."""
    if g.cfg.self_no_feedback:
        return False
    for _, row in _recent_actions(g):
        if row.data["thread"] == thread:
            return row.ref == ref
    return False


def recent_operation(g):
    for _, row in _recent_actions(g):
        operation = dict(state=row.data["state"], receipt=row.ref)
        if publication := verified_publication(row.data):
            operation["publication"] = publication
            if not g.cfg.self_no_feedback and g.j._domain == "synthetic":
                from .publication_storage import comparison
                if storage := comparison(g.j, row):
                    operation["publication_storage"] = storage
        for effect in row.data.get("effects", ()):
            read_ref = (effect.get("read") or {}).get("ref")
            if read_ref and (result := directly_read_effect(g, row.data["id"], read_ref)):
                return dict(operation, effect=result)
        unstarted = row.data.get("attempts") == 0 and row.data.get("reason") == "unstarted_slice_closed"
        return dict(operation, effect={"attribution":"none_dispatched" if unstarted else "unbound"})
    return None


def directly_read_effect(g, action, observation_ref):
    """Require an existing action-to-independent-read link. Other changes are unattributed."""
    j = g.j
    row = j.get("action", action)
    if not row:
        return None
    event = j.events[row.ref]
    unit = j.get("unit", row.data["request"])
    if (not unit or event["kind"] != "action.terminal" or event["epoch"] != j.epoch
            or event["grant"] != j.grant or event["boot"] != j.boot or row.data["state"] != "finished"
            or row.data.get("pending") or row.data.get("partial") or row.data.get("rc") != 0
            or row.data.get("fence") != unit.data.get("fence")
            or row.data.get("fence") != g.controls.fence("monolith")):
        return None
    from .public import read_outcomes
    if read_outcomes(row.data, parents(event, j.detail(row.ref))).get(observation_ref) == "ok":
        return dict(attribution="own_verified_effect", refs=[row.ref, observation_ref])
    return None
