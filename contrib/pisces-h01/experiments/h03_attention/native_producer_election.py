"""Synthetic native Inbox, Threads and Workspace publishers."""
from pisces_h01.codec import key, Rejected
from pisces_h01.continuity.journal import change, safe
from pisces_h01.continuity.scope import RETRACTIONS
from pisces_h01.continuity.threads import Threads

from journal_election import JournalElection
from nominations import EvidenceHead, Nominations, Proposal
from shadow import fingerprint, project

SCHEMA="pisces.experimental.native_producer_election/2"
CHANNELS={"observation":"perception","continuation":"continuation","world":"perception"}
PRIORITY={"observation":.82,"continuation":.73,"world":.78}
WORLD={"belief","forecast","contradiction","prediction_error","prediction_confirmation","coverage_gap"}
LIMIT=8


class NativeProducers(JournalElection):
    fence_schema=SCHEMA

    def __init__(self,gate):
        super().__init__(gate.j)
        if any(p.external for p in gate.providers.values()):
            raise ValueError("synthetic local producers only")
        self.gate=gate
        self.id=key("native-producer-election",SCHEMA,self.j.control.root,*self.scope)
        self.board=Nominations(CHANNELS)
        self.signatures={}
        self.rebuilds={kind:0 for kind in CHANNELS}
        self.channels={}

    def eligible(self,row):
        return bool(row and set(row.domains)==set(self.scope))

    def coordinates(self,kind):
        j=self.j
        out=[]
        if kind=="observation":
            for root,head in j.items("stream").items():
                item=head.data
                row=j.get("inbox",item["id"])
                if item["phase"] in ("final","edited") and self.eligible(row) and self.eligible(head):
                    out.append((root,row.ref,item["revision"],item["id"],head.ref))
        elif kind=="continuation":
            for tid,row in j.items("workset").items():
                t=j.get("thread",tid)
                if (self.eligible(t) and self.eligible(row) and not j.get("followup",tid)
                        and t.data["state"]!="archived" and row.data["material"].get("continuations")):
                    out.append((key("native-continuation",tid),row.ref,row.version,tid,None))
        else:
            board=j.get("cursor","board")
            workspace=self.gate.compiler.workspace
            if workspace and board:
                for ident in board.data["selected"]:
                    row=j.get("workspace",ident)
                    if self.eligible(row) and workspace.alive(row,ident) and row.data["content"]["kind"] in WORLD:
                        out.append((key("native-world",ident),row.ref,row.version,ident,board.ref))
            return out[:LIMIT]
        return sorted(out,key=lambda x:(j.events[x[1]]["seq"],x[0]),reverse=True)[:LIMIT]

    def current(self,kind,coordinate,*,thread=None,role="monolith"):
        root,ref,version,native,owner=coordinate
        j=self.j
        if kind=="observation":
            row=j.get("inbox",native)
            head=j.get("stream",root)
            if (not self.eligible(row) or row.ref!=ref or not self.eligible(head)
                    or head.ref!=owner or head.data["id"]!=native or head.data["revision"]!=version
                    or head.data["phase"] not in ("final","edited")):
                return None
            value=row.data["observation"]
            if (key("segment",value["source"],value["segment"])!=root
                    or thread is not None and thread not in value["threads"]):
                return None
            return dict(text=value["content"],phase=value["phase"],revision=version,effects=value["effects"])
        if role!="monolith":
            return None
        if kind=="continuation":
            if (root!=key("native-continuation",native) or thread not in (None,native)
                    or j.get("followup",native)
                    or not self.eligible(j.get("thread",native))
                    or not self.eligible(j.get("workset",native))):
                return None
            t,w=Threads(j).get(native)
            cs=w.data["material"].get("continuations",())
            if w.ref==ref and w.version==version and t.data["state"]!="archived" and cs:
                return dict(last=cs[-1],revision=version)
        if kind=="world":
            workspace=self.gate.compiler.workspace
            board=j.get("cursor","board")
            row=j.get("workspace",native)
            if (root==key("native-world",native) and workspace and board and board.ref==owner
                    and native in board.data["selected"] and self.eligible(row) and row.ref==ref
                    and row.version==version and workspace.alive(row,native)):
                item=row.data["content"]
                if item["kind"] in WORLD:
                    return dict(kind=item["kind"],projection=item["data"],dependencies=row.data["dependencies"])
        return None

    def tick(self):
        j=self.j
        with j._mutex:
            prior=j.get("cursor",self.id)
            if prior and prior.data["epoch"]!=j.epoch:
                self.board=Nominations(CHANNELS)
                self.signatures.clear()
                self.channels.clear()
            dirty=[]
            for kind in CHANNELS:
                coords=tuple(self.coordinates(kind))
                if coords==self.signatures.get(kind):
                    continue
                self.signatures[kind]=coords
                self.rebuilds[kind]+=1
                dirty.append(kind)
                sources,proposals={},[]
                for coord in coords:
                    root,ref,version,native,owner=coord
                    current=self.current(kind,coord)
                    if current is None:
                        continue
                    try:
                        safe(current)
                    except (Rejected,ValueError):
                        continue
                    sources[root]=dict(channel=kind,coordinate=coord)
                    proposals.append(Proposal(native,((root,version,{"ref":ref,"owner_ref":owner}),),PRIORITY[kind]))
                self.channels[kind]=sources
                self.board.update(kind,self.rebuilds[kind],proposals)
            if not dirty and prior:
                return prior.ref
            generation=prior.data["generation"]+1 if prior else 1
            sources={r:s for b in self.channels.values() for r,s in b.items()}
            elected=self.board.elect(generation,
                {r:EvidenceHead(s["coordinate"][2],self.scope) for r,s in sources.items()},
                slots=8,byte_cap=4096)
            used={r:sources[r] for u in elected.decision["selected"] for r,_ in u["roots"]}
            saved=dict(schema=SCHEMA,epoch=j.epoch,grant=j.grant,generation=generation,
                       decision=elected.decision,digest=elected.digest,
                       producer_versions=elected.producer_versions,sources=used)
            return j.emit("workspace.selected",[change("cursor",self.id,prior,saved)],
                          sorted({s["coordinate"][1] for s in used.values()}),
                          facts=dict(experiment=SCHEMA,generation=generation,dirty=dirty),domains=self.scope)

    def signed(self,head):
        m=head.data
        event=self.j.events[head.ref]
        selected={root:(version,card["body"]) for unit in m["decision"]["selected"]
                  for (root,version),card in zip(unit["roots"],unit["cards"],strict=True)}
        return (m["schema"]==SCHEMA and event["kind"]=="workspace.selected"
                and self.j.detail(head.ref)["facts"].get("experiment")==SCHEMA
                and m["digest"]==fingerprint([m["generation"],m["producer_versions"],m["decision"]])
                and set(event["refs"])=={s["coordinate"][1] for s in m["sources"].values()}
                and set(selected)==set(m["sources"])
                and all(root==s["coordinate"][0] and selected[root]==(
                    s["coordinate"][2],{"ref":s["coordinate"][1],"owner_ref":s["coordinate"][4]})
                    for root,s in m["sources"].items()))

    def projected_live(self,head,projected,envelope):
        if not self.signed(head) or not self.eligible(head):
            return False
        sources={s["coordinate"][1]:s for s in head.data["sources"].values()}
        return bool(projected and projected<=sources.keys() and all(
            self.current(sources[ref]["channel"],sources[ref]["coordinate"],
                         thread=envelope["thread"],role=envelope["role"]) is not None
            for ref in projected))

    def frame(self,gate,inv,profile):
        j=self.j
        with j._mutex:
            head=j.get("cursor",self.id)
            t,w=Threads(j).get(inv.thread)
            scope=set(t.domains+w.domains)|set(inv.domains)|{j._domain}
            for ref in inv.sources:
                if ref in j.events:
                    scope.update(j.events[ref]["domains"])
            if not (head and gate is self.gate and scope==set(self.scope)
                    and scope<=set(profile.domains) and self.eligible(head)
                    and head.data["epoch"]==j.epoch and head.data["grant"]==j.grant):
                return None
            if not self.signed(head):
                raise ValueError("invalid native producer election")
            m=head.data
            eligible={r:current for r,s in m["sources"].items()
                      if (current:=self.current(s["channel"],s["coordinate"],thread=inv.thread,role=inv.role)) is not None}
            selected=project(m["decision"],scope,{r:m["sources"][r]["coordinate"][2] for r in eligible})
            cards,refs=[],set()
            deps={RETRACTIONS:gate.inbox.deps.version(RETRACTIONS)}
            for unit in selected:
                root,version=unit["roots"][0]
                src=m["sources"][root]
                live=eligible[root]
                ref=src["coordinate"][1]
                refs.add(ref)
                deps.update(live.get("dependencies",{}))
                deps.update((name,gate.inbox.deps.version(name)) for name in live.get("effects",()))
                cards.append(dict(id=unit["id"],kind="native_"+src["channel"],scope=unit["scope"],
                             refs=[ref],body=dict(value=live,source_version=version,
                             generation=m["generation"],digest=m["digest"])))
            return dict(cards=cards,refs=sorted(refs),event=head.ref,dependencies=deps,native_cards=[],recalls={})
