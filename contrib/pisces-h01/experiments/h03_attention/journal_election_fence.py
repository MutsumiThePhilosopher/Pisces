"""Synthetic-only fence through native Gateway validity and presentation."""
from contextlib import contextmanager
from unittest.mock import patch

from journal_election import SCHEMA
from native_sources import snapshot
from pisces_h01.codec import require


class NativeElectionFence:
    """No separate store: inspect the unit and signed current Journal cursor."""

    def __init__(self, election):
        self.election=election
        self.j=election.j
        self.schema=getattr(election,"fence_schema",SCHEMA)

    def shown(self, manifest):
        """Only recognize election events written by this experiment."""
        j=self.j
        parts=[]
        for part in manifest["included"]:
            if part["kind"]!="image_workspace":
                continue
            for ref in part["refs"]:
                event=j.events.get(ref)
                if (event and event["kind"]=="workspace.selected" and
                    j.detail(ref)["facts"].get("experiment")==self.schema):
                    parts.append((ref,part))
        return parts

    def live(self, envelope, manifest):
        j=self.j
        matches=self.shown(manifest)
        if not matches:
            return True
        if len(matches)!=1:
            return False
        event,part=matches[0]
        head=j.get("cursor",self.election.id)
        if (not head or head.ref!=event or head.data["schema"]!=self.schema
                or head.data["epoch"]!=envelope["epoch"] or head.data["epoch"]!=j.epoch
                or head.data["grant"]!=envelope["grant"] or head.data["grant"]!=j.grant
                or set(part["domains"])!=set(self.election.scope)):
            return False
        projected=set(part["refs"])-{event}
        native=getattr(self.election,"projected_live",None)
        if native is not None:
            return native(head,projected,envelope)
        source={s["input_ref"]:s for s in head.data["sources"].values()}
        if not projected or not projected<=source.keys():
            return False
        valid={s.input_ref:s for s in snapshot(
            j,[source[ref]["input_id"] for ref in projected]).values()}
        if set(valid)!=projected:
            return False
        for ref,item in valid.items():
            expected=source[ref]
            if (item.revision!=expected["revision"] or tuple(item.domains)!=tuple(expected["domains"])
                    or not set(item.domains)<=set(part["domains"])
                    or envelope["thread"] not in j.get("inbox",item.input_id,required=True)
                        .data["observation"]["threads"]):
                return False
        return True

    @contextmanager
    def install(self, gate):
        """Opt-in instance hook; no change to runtime or permanent configuration."""
        j=self.j
        if gate.j is not j or j._domain!="synthetic" or any(
             provider.external for provider in gate.providers.values()):
            raise ValueError("synthetic local adapters only")
        original_valid=gate.valid
        original_start=gate.ledger.start

        def valid(envelope, *, allow_pending=False, effect=True):
            with j._mutex:
                if not original_valid(envelope,allow_pending=allow_pending,effect=effect):
                    return False
                row=j.get("unit",envelope["request"])
                # Transport/accounting reconciliation stays independent of
                # whether a presented snapshot can still authorize effects.
                return not effect or bool(row and self.live(envelope,row.data["manifest"]))

        def start(packet,candidates,inbox,wire_hash,*,ticket=None):
            # The same native Journal mutex covers exact live heads and the
            # receipt append. No gap where a new revision can slip between.
            with j._mutex:
                require(self.live(packet.envelope,packet.manifest),"stale_common_election")
                return original_start(packet,candidates,inbox,wire_hash,ticket=ticket)

        with self.election.install(gate),patch.object(gate,"valid",valid), \
                patch.object(gate.ledger,"start",start):
            yield
