"""Forward acknowledged output across one planned block of a single foreground span.

The only volatile value is the preceding owner's map of verified delivery digests.
No new reply job, plaintext history, permission, or persistent recovery token.
"""
from dataclasses import dataclass

from pisces_h01.codec import hashed,one,require,uid
from pisces_h01.continuity.journal import digest,integer
from pisces_h01.continuity.policy import Grant,MIXED


def verified_pair(store,instance,binding):
    """Admit only a digest of the current installation's transport pseudonym."""
    from .slack_gate import address
    store.allowed()
    file=store.root/"identity"
    if not file.exists():
        return None
    record=store.read(file)
    seed=bytes.fromhex(record["salt"])
    require(len(seed)==32 and record["instance"]==instance,"feedback_pairing")
    return hashed(address(seed,binding))


@dataclass(frozen=True)
class Previous:
    grant: str
    stamp: str
    block: int
    state: str
    root: str
    pairing: str
    posts: tuple

    def match(self,grant,carry,admission,pairing):
        require(grant.paired_dm and grant.purpose=="private" and grant.policy_version==MIXED
                and grant.terra_spent is not None and grant.id!=self.grant
                and self.grant==carry["previous"]==admission["last_grant"]
                and self.stamp==carry["authority"] and self.block+1==carry["block"]
                and self.state==admission["continuity_digest"] and self.root==admission["root"]
                and self.pairing==pairing,"previous_feedback_scope")
        return (self.grant,[p[0] for _,p in self.posts]),dict(self.posts)


def capture(path,info,frame,posts,pairing):
    """Called only after a fully closed, checked block qualified to advance."""
    if not posts:
        return None
    from .managed_period import read
    g=Grant.load(info["authority"])
    carry=info["carry"]
    stamp=read(path/"sealed")
    require(g.paired_dm and g.policy_version==MIXED and g.purpose=="private"
            and g.terra_spent is not None and path.name=="v2-"+g.id
            and info["root"]==frame["root"]==stamp["root"]
            and frame["grant"]==g.id and stamp["digest"]==frame["digest"]
            and info["previous"]+1==stamp["generation"] and stamp["stopped"]
            and stamp["replay_matches"] and stamp["ok"] and not any(stamp["pending"].values())
            and not frame["mail"]["unknown"] and not frame["mail"]["fault"]
            and len(posts)==frame["mail"]["sent"] and len(posts)<=g.calls*g.reply_parts,
            "previous_feedback_unsealed")
    values={}
    for out,(ident,body,purpose,index) in posts.items():
        result=read(path/("mail-receipt-"+uid(ident)))
        sent=read(path/("mail-attempt-"+ident))
        require(result["status"]=="delivered" and result["key"]==sent["key"]==ident and
                result["grant"]==sent["grant"]==g.id and sent["out"]==uid(out)
                and sent["purpose"]==one(purpose,("reply","share","answer"))
                and sent["index"]==integer(index,1,g.reply_parts),"previous_feedback_receipt")
        values[out]=(ident,digest(body),purpose,index)
    require(hashed({p[0]:"sent" for p in values.values()})==frame["confirmed_hash"],
            "previous_feedback_set")
    return Previous(g.id,digest(carry["authority"]),integer(carry["block"],1),digest(frame["digest"]),
                    uid(frame["root"]),digest(pairing),tuple(sorted(values.items())))


def verified_ids(path,g):
    """Reader-side check. No body, delivery capability or model access here."""
    if not (g.purpose=="private" and g.paired_dm and g.terra_spent is not None):
        return set()
    from .managed_period import read
    current=read(path/"grant")
    next_=current["carry"]
    if next_["block"]<=1:
        return set()
    prev=path.parent/("v2-"+uid(next_["previous"]))
    origin=read(prev/"grant")
    seal=read(prev/"sealed")
    carry=origin["carry"]
    require(path.name=="v2-"+g.id and current["authority"]["id"]==g.id and
            origin["authority"]["id"]==next_["previous"] and
            carry["block"]+1==next_["block"] and carry["span"]==next_["span"]
            and carry["authority"]==next_["authority"] and
            all(current[k]==origin[k] for k in ("root","instance","original_guard")) and
            origin["previous"]+1==current["previous"]==seal["generation"] and
            current["previous_digest"]==seal["digest"] and seal["replay_matches"] and
            seal["stopped"] and seal["ok"],"previous_feedback_scope")
    ids=set()
    for attempt in prev.glob("mail-attempt-*"):
        sent=read(attempt)
        ident=uid(sent["key"])
        result=read(prev/("mail-receipt-"+ident))
        require(attempt.name=="mail-attempt-"+ident and result["key"]==ident and
                result["grant"]==sent["grant"]==next_["previous"],"previous_feedback_receipt")
        if result["status"]=="delivered":
            ids.add(ident)
    require(len(ids)==seal["mail"]["sent"],"previous_feedback_set")
    return ids
