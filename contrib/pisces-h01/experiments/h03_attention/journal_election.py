"""One synthetic native-Journal election with read-only consumer projections."""
from dataclasses import asdict
from unittest.mock import patch

from pisces_h01.codec import key
from pisces_h01.continuity.journal import change
from pisces_h01.continuity.scope import RETRACTIONS
from pisces_h01.continuity.threads import Threads

from native_sources import Source, snapshot
from nominations import EvidenceHead
from shadow import fingerprint, project

SCHEMA="pisces.experimental.common_election/1"


class JournalElection:
    """A test-only producer bridge. The native journal owns the signed decision."""

    def __init__(self, journal):
        if journal._domain!="synthetic":
            raise ValueError("test requires synthetic native journal")
        self.j=journal
        self.scope=("synthetic",)
        self.id=key("shared-image-trial",journal.control.root,*self.scope)

    def publish(self, board, generation, inputs, *, slots=3, byte_cap=3200):
        """Elect once and only from exact live source heads."""
        j=self.j
        with j._mutex:
            old=j.get("cursor",self.id)
            if old and generation<=old.data["generation"]:
                raise ValueError("superseded common election")
            sources=snapshot(j,inputs)
            selection=board.elect(generation,
                {root:EvidenceHead(s.revision,s.domains) for root,s in sources.items()},
                slots=slots,byte_cap=byte_cap)
            roots={root for unit in selection.decision["selected"] for root,_ in unit["roots"]}
            used={root:sources[root] for root in sorted(roots)}
            if any(s.domains!=self.scope for s in used.values()):
                raise ValueError("unexpected evidence scope")
            saved=dict(schema=SCHEMA,epoch=j.epoch,grant=j.grant,scope=list(self.scope),
                       generation=generation,producer_versions=selection.producer_versions,
                       decision=selection.decision,digest=selection.digest,
                       sources={root:asdict(s) for root,s in used.items()})
            return j.emit("workspace.selected",[change("cursor",self.id,old,saved)],
                         [s.input_ref for s in used.values()],
                         facts=dict(experiment=SCHEMA,generation=generation,digest=selection.digest),
                         domains=self.scope)

    def frame(self, gate, inv, profile):
        """Validate live visible sources and render committed units; never re-elect."""
        j=self.j
        with j._mutex:
            head=j.get("cursor", self.id)
            if not head:
                return None
            data=head.data
            t,w=Threads(j).get(inv.thread)
            scope=set(t.domains+w.domains)|set(inv.domains)|{j._domain}
            for ref in inv.sources:
                if ref in j.events:
                    scope.update(j.events[ref]["domains"])
            if (scope!=set(self.scope) or not scope<=set(profile.domains)
                or set(head.domains)!=scope or data["grant"]!=j.grant or data["epoch"]!=j.epoch):
                return None
            expected=fingerprint([data["generation"],data["producer_versions"],data["decision"]])
            if data!=j.detail(head.ref)["changes"][0]["data"] or data["digest"]!=expected:
                raise ValueError("invalid common election record")
            signed=j.events[head.ref]
            if signed["kind"]!="workspace.selected" or self.scope!=tuple(signed["domains"]):
                raise ValueError("invalid common election event")
            original={root:Source(**dict(raw,domains=tuple(raw["domains"])))
                      for root,raw in data["sources"].items()}
            if set(signed["refs"])!={s.input_ref for s in original.values()}:
                raise ValueError("decision source references changed")
            live=snapshot(j,[s.input_id for s in original.values()])
            observations={}
            for root,s in live.items():
                if original.get(root)!=s or not set(s.domains)<=scope:
                    continue
                row=j.get("inbox",s.input_id,required=True).data["observation"]
                if inv.thread in row["threads"]:
                    observations[root]=row
            groups=project(data["decision"],scope,{root:live[root].revision for root in observations})
            cards,refs=[],set()
            dependencies={RETRACTIONS:gate.inbox.deps.version(RETRACTIONS)}
            for unit in groups:
                current={root:live[root] for root,_ in unit["roots"]}
                unit_refs=sorted({s.input_ref for s in current.values()})
                payload=[]
                for root,source in current.items():
                    observed=observations[root]
                    payload.append(dict(input=source.input_id,revision=source.revision,
                                        text=observed["content"]))
                    for tag in observed["effects"]:
                        dependencies[tag]=gate.inbox.deps.version(tag)
                cards.append(dict(id=unit["id"],kind="common_observation",scope=unit["scope"],
                                  refs=unit_refs,body=dict(generation=data["generation"],
                                      digest=data["digest"],observations=payload)))
                refs.update(unit_refs)
            return dict(cards=cards,refs=sorted(refs),event=head.ref,dependencies=dependencies,
                        native_cards=[],recalls={})

    def install(self, gate):
        """Trial hook on one isolated real Gateway; neither compiler nor receipt is mocked."""
        if (gate.j is not self.j or not gate.image_cognition
                or any(p.external for p in gate.providers.values())):
            raise ValueError("synthetic image Gateway required")
        return patch.object(gate.image_cognition,"frame",
                            lambda inv,profile:self.frame(gate,inv,profile))
