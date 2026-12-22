"""No-network readiness report for the H01 image-cognition joint trial.

Probes the existing isolation contract and tests provider admission before
loading an identity, credentials, model client or operator slot.
"""
from dataclasses import replace
from types import SimpleNamespace

from pisces_h01.codec import Rejected
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.policy import Backend, Grant, MIXED
from pisces_h01.continuity.providers.compat import Ephemeral
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.scheduler import Scheduling
from sandbox.profile import preflight as isolation_preflight


def rejection(work):
    """Report only the stable rejection reason, not source or environment."""
    try:
        work()
    except Rejected as e:
        return str(e)
    return None


def boundary():
    # Exact external model labels in these profile-only probes are not claims
    # that a model is running. No adapter transport is instantiated.
    local = ("synthetic",)
    terra = Backend("codex", "gpt-6.1-terra", "codex_ephemeral", 4, local, max_output=4096)
    flash = companion(4, "synthetic")
    cfg = Scheduling(image_cognition=True)
    grant = Grant(uuid4(), 120000, 120000, 4, "codex", (terra, flash), mode="active", scheduling=cfg)
    controls = SimpleNamespace(grant=grant)

    def fixture(**changes):
        return {key: SimpleNamespace(external=changes.get(key, False)) for key in grant.backends}

    # Deliberately missing runtime state. A guard regression must not reach
    # construction of the journal or create any provider request.
    def denied_route(providers, *, mirror=None):
        return rejection(lambda: Gateway(None, controls, providers, mirror=mirror))

    private = ("private", "workspace", "slack", "public")
    # A legacy, non-image private grant retains its own five-minute
    # cadence. Do not copy the synthetic runner's zero-delay default.
    paired = replace(grant, profiles=(replace(terra, domains=private), companion(4, "private")),
                     rest_ms=300_000,
                     scheduling=Scheduling(), purpose="private", paired_dm=True,
                     policy_version=MIXED)
    return {
        "offline_synthetic_grant": grant.scheduling.image_cognition,
        "existing_paired_private_without_image": paired.policy_version == MIXED,
        "live_terra_on_synthetic_identity": rejection(lambda: Ephemeral(
            grant, None, auth={"pin": terra.model})),
        "external_terra_on_image_gateway": denied_route(fixture(codex=True)),
        "external_flash_on_image_gateway": denied_route(fixture(deepseek=True)),
        "external_pair_on_image_gateway": denied_route(fixture(codex=True, deepseek=True)),
        "mirrored_image_gateway": denied_route(fixture(), mirror=object()),
        "private_pair_requesting_image": rejection(lambda: replace(paired, scheduling=cfg)),
    }


EXPECTED = {
    "offline_synthetic_grant": True,
    "existing_paired_private_without_image": True,
    "live_terra_on_synthetic_identity": "compat_disabled",
    "external_terra_on_image_gateway": "image_cognition_offline",
    "external_flash_on_image_gateway": "image_cognition_offline",
    "external_pair_on_image_gateway": "image_cognition_offline",
    "mirrored_image_gateway": "image_cognition_offline",
    "private_pair_requesting_image": "image_cognition_scope",
}


def report():
    guard = boundary()
    host = isolation_preflight()
    valid = guard == EXPECTED
    blockers = []
    if not host["namespaces"]:
        blockers.append("native_namespaces_unavailable")
    if not host["kernel_children"]:
        blockers.append("native_descendant_tracking_unavailable")
    if not host["live_ready"] and not blockers:
        blockers.append("native_isolation_unavailable")
    if valid:
        blockers.append("image_live_pair_scope_not_implemented")
    else:
        blockers.append("unexpected_authority_result")
    return {
        "schema": "pisces.h01.image-dual-preflight/1",
        "check_only": True,
        "guard_matches_expected": valid,
        "host": host,
        "authority": guard,
        "blockers": blockers,
        "model_calls": 0,
        "live_trial_ready": False,
    }


def pair_receipts(j, producer_request, consumer_request):
    """Certify same-owner handoff in an already authenticated journal.

    This confirms runtime provenance, not the authenticity of either model.
    Use the owner/transport evidence separately before calling a run live.
    Returns receipt coordinates and counters only; never prompt or response.
    """
    from pisces_h01.codec import require
    first = j.get("unit", producer_request, required=True).data
    second = j.get("unit", consumer_request, required=True).data
    units = (first, second)
    require(all(x["grant"] == j.grant and x["epoch"] == j.epoch for x in units),
            "pair_owner")
    require(first["thread"] != second["thread"] and first["session"] != second["session"]
            and {x["provider"] for x in units} == {"codex", "deepseek"}, "pair_lanes")
    require(all(x["role"] == "monolith" and x["state"] == "completed"
                and x["accounting"] == "known" for x in units), "pair_accounting")
    require(not any(x.data["state"] in ("unknown", "running", "reserved", "cancelling")
                    for x in j.items("unit").values() if x.data["grant"] == j.grant),
            "pair_unsettled")
    source = second["manifest"].get("peer_relay")
    require(source and source in second["manifest"]["refs"], "pair_signed_source")
    event = j.detail(source)
    require(event["facts"].get("unit") == producer_request and
            event["facts"].get("thread") == first["thread"] and
            event["facts"].get("workspace_citations"), "pair_causal_source")
    relay = j.get("access", "peer-relay." + second["thread"], required=True).data
    require(relay["state"] in ("settled", "stale") and relay["source"] == source
            and relay["producer"] == first["thread"] and relay["epoch"] == j.epoch
            and relay["grant"] == j.grant, "pair_settlement")
    require(first["presented"] <= first["ended_at"] <= second["presented"] <= second["ended_at"],
            "pair_order")
    for u in units:
        receipt = u["receipt"]
        require(receipt["provider"] == u["provider"] and receipt["model"] == u["model"] and
                receipt["request"] == u["request"] and receipt["grant"] == u["grant"] and
                receipt["epoch"] == u["epoch"] and receipt["remote_end"] and
                receipt["harness_end"], "pair_terminal")
    return dict(
        kind="same_owner_runtime_handoff", provider_authenticity="unverified",
        settlement=relay["state"], root=j.control.root, grant=j.grant, epoch=j.epoch,
        source=source, units=[dict(
            request=u["request"], provider=u["provider"], model=u["model"],
            presented=u["presented"], ended_at=u["ended_at"], amount=u["amount"],
            in_tok=u["receipt"]["usage"]["in_tok"],
            out_tok=u["receipt"]["usage"]["out_tok"],
        ) for u in units])
