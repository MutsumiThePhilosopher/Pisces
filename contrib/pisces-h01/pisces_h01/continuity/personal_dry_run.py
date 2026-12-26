"""Observe native H03 with the approved private owner and no connected transport."""
from dataclasses import dataclass, field

from ..codec import require
from .care_candidate import KIND
from .journal import digest, replay
from .personal_migration import retire
from .personal_runtime import ApprovedLabels, MountedProfile, State, read, start


def offline_gateway(journal, controls, pair_digest):
    """Build the native Gateway shape inside an already authorized Journal owner."""
    from sandbox.period_channel import Port, Remote
    from sandbox.period_flash import Link
    from .gateway import Gateway
    from .native import Host

    grant = controls.grant
    require(grant.research_inbox and journal._domain == grant.purpose == "private",
            "cold_native_scope")
    terra = Remote(Port(None, None), grant.backends["codex"])
    flash = Link(terra, grant.backends["deepseek"])
    gate = Gateway(journal, controls, {"codex": terra, "deepseek": flash},
                   mirror=terra.reserve, workspace=True, common_attention=True)
    terra.gate = gate
    gate.compiler.pair_digest = digest(pair_digest)
    gate.mirror = Host(gate, None).before
    gate.cwm.check()
    return gate


@dataclass(frozen=True)
class Observation:
    """Local proof only. Copy aggregate() to shared status, if authorized."""
    blank_board: str = field(repr=False)
    selected_board: str = field(repr=False)
    archive_ref: str = field(repr=False)
    concern_states: tuple = field(repr=False)
    elected: tuple = field(repr=False)
    current_facts: int
    unavailable_records: int
    signs: tuple = field(repr=False)

    def aggregate(self):
        from collections import Counter

        return dict(control="same_owner_without_history", candidate_states=dict(Counter(
                        state for _, state in self.concern_states)), selected=len(self.elected),
                    current_facts=self.current_facts, unavailable_records=self.unavailable_records,
                    external_model_calls=0, messages=0, actions=0, independent_effect="NOT_RUN")


def _guard(gate, profile, verify_local):
    from sandbox.period_channel import Port

    require(type(profile) is MountedProfile and callable(verify_local)
            and profile.permit.domain == "private", "cold_native_scope")
    gate.cwm.check()
    transport = gate.providers["codex"]
    board = gate.compiler.workspace
    require(type(transport.io) is Port and transport.io.reader is None and transport.io.writer is None
            and transport.listener is None and transport.active is None and transport.mail is None
            and gate.runner is None and gate.active is None and not gate.admitting
            and not gate.queue and not gate.detached and not board.tasks and not gate.ledger.pending()
            and getattr(gate, "personal_archive_labels", None) is None,
            "cold_connected_owner")
    require(verify_local(gate, profile.permit) is True, "cold_local_approval")
    return board


def _selected(board):
    j = board.j
    row = j.get("cursor", "board", required=True)
    return tuple((ident, item) for ident in row.data["selected"]
                 if (item := j.get("workspace", ident, required=True)).data["content"]["kind"] == KIND)


def observe(gate, profile, verify_local):
    """Run matching H03 passes without starting Gateway, Broker or provider loops.

    The host verifies the isolated local copy and the exact observation permit.
    Generated aliases have no semantic content and expire before this call returns.
    """
    board = _guard(gate, profile, verify_local)
    j = gate.j
    start_event = len(j.order)
    blank = board.refresh(reader=profile.permit.thread)
    require(not _selected(board), "cold_blank_care")
    view = start(gate, profile)
    states = tuple(sorted((topic, item.state) for topic, item in view.concerns.items()))
    active = tuple(topic for topic, state in states if state == "active")
    aliases = tuple((topic, f"Local review {index + 1}") for index, topic in enumerate(active))
    topics = {alias: topic for topic, alias in aliases}
    # The existing label cap is part of the native admission profile. Fail
    # explicitly rather than observing a truncated or hand-picked set.
    require(len(aliases) <= 16, "cold_active_scope_limit")
    chosen = ()
    local_scope = bool(aliases)
    try:
        if local_scope:
            labels = ApprovedLabels(profile, aliases, profile.permit.until,
                lambda permit, values, until: local_scope and permit == profile.permit
                and values == aliases and until == profile.permit.until and verify_local(gate, permit) is True)
            start(gate, profile, labels=labels)
        selected = board.refresh(reader=profile.permit.thread)
        chosen = _selected(board)
        elected = tuple(topics[row.data["content"]["data"]["opportunity"]] for _, row in chosen)
    finally:
        local_scope = False
        gate.personal_archive_labels = None
        require(all(not board.alive(row, ident) for ident, row in chosen), "cold_publication_revocation")
        board.refresh(reader=profile.permit.thread)
    signs = tuple(j.events[ref]["kind"] for ref in j.order[start_event:])
    require(all(kind.startswith("workspace.") for kind in signs),
            "cold_side_effect")
    return Observation(blank, selected, view.archive_ref, states, elected,
                       len(view.current_facts), len(view.unavailable), signs)


def withdraw(gate, profile, receipt, verify_local):
    """Retire the mounted reference in the same isolated native owner."""
    _guard(gate, profile, verify_local)
    return retire(gate, profile.permit, receipt)


def check_mount(gate, profile, verify_local, *, previous=None):
    """Verify a mounted owner by replay and report comparison counts without values."""
    _guard(gate, profile, verify_local)
    require(previous is None or type(previous) is State, "cold_previous_view")
    current = read(gate, profile)
    require(replay(gate.j.control).checksum() == gate.j.checksum(), "cold_replay")
    report = dict(status="native_mount_verified", history_labels=len(current.historical),
                  current_facts=len(current.current_facts), unavailable_records=len(current.unavailable),
                  conflicts=len(current.conflicts))
    if previous is not None:
        report.update(history_matches=current.historical == previous.historical,
                      current_matches=current.current_facts == previous.current_facts,
                      same_receipt=current.archive_ref == previous.archive_ref)
    return report
