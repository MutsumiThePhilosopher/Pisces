"""Reconstructed isolated compact native attention proof (host-only authority)."""
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
import json

from pisces_h01.continuity.cognition_attention import select, charge

MAX_REFS=4096
MAX_CARDS=256
SCHEMA_KEYS=frozenset(("id","kind","refs","scope","priority","question","body",
                       "goal","subject","concern_id","permission"))
AUTH_KEYS=frozenset(("authority","allowed_refs","allowed_by_scope","grants",
                     "alias_map","proof_map","review_digest","authorization","api_key"))


def _json(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"),
                      allow_nan=False)


def _digest(*parts):
    return sha256(_json(parts).encode()).hexdigest()


def _label(s):
    return type(s) is str and bool(s.strip()) and len(s)<=1024


def _scope(value):
    if not isinstance(value,(list,tuple)) or not value or not all(map(_label,value)):
        raise ValueError("invalid scope")
    if len(set(value))!=len(value):
        raise ValueError("duplicate scope")
    return tuple(sorted(value))


def _authority(value):
    if type(value) is not dict: raise ValueError("invalid authority")
    result={}
    for scope,refs in value.items():
        key=_scope(scope)
        if key in result or isinstance(refs,(str,bytes)):
            raise ValueError("ambiguous scope")
        packed=frozenset(refs)
        if len(packed)>MAX_REFS or not all(map(_label,packed)):
            raise ValueError("invalid refs")
        result[key]=packed
    return result


def _base36(n):
    chars="0123456789abcdefghijklmnopqrstuvwxyz"
    out=""
    while n:
        n,r=divmod(n,36)
        out=chars[r]+out
    return out or "0"


def _presentation_safe(card,refs):
    def matches(value):
        return any(value==r or len(r)>=12 and r in value for r in refs)
    def walk(obj):
        if type(obj) is str: return not matches(obj)
        if type(obj) is dict:
            return all(type(k) is str and k not in AUTH_KEYS and
                       (k in SCHEMA_KEYS or not matches(k)) and walk(v)
                       for k,v in obj.items())
        if isinstance(obj,(list,tuple)):return all(walk(x) for x in obj)
        return obj is None or type(obj) in (int,float,bool)
    return walk({k:v for k,v in card.items() if k!="refs"})


def _normalize(card):
    if type(card) is not dict or not {"id","kind","refs","scope","priority","body"}<=set(card):
        raise ValueError("invalid card")
    if set(card)-{"id","kind","refs","scope","priority","body","question"}:
        raise ValueError("unknown card fields")
    if not _label(card["id"]) or not _label(card["kind"]):
        raise ValueError("invalid card id")
    if type(card["priority"]) not in (int,float) or not isfinite(card["priority"]):
        raise ValueError("invalid priority")
    refs=card["refs"]
    if (not isinstance(refs,(tuple,list)) or not refs or len(refs)>MAX_REFS
        or not all(map(_label,refs)) or len(set(refs))!=len(refs)):
        raise ValueError("invalid card refs")
    _scope(card["scope"])
    if card.get("question") is not None and not _label(card["question"]):
        raise ValueError("invalid question")
    return _json(card)


@dataclass(frozen=True)
class CompactSelection:
    # The full cards and map never leave the host.
    _board_json:str
    _full_json:str
    _aliases_json:str
    generation:str
    _integrity:str
    budget:int

    @property
    def board(self):
        return json.loads(self._board_json)


@dataclass(frozen=True)
class Resolution:
    state:str
    card:dict|None=None


def compact_select(candidates, *, allowed_by_scope, generation,wait_age=None,
                   lane_age=None,slots=4,bytes_budget=4096,presented=()):
    """Native generic competition, full refs preserved in host provenance map."""
    allowed=_authority(allowed_by_scope)
    if not _label(generation):raise ValueError("invalid generation")
    if not isinstance(slots,int) or not isinstance(bytes_budget,int) or slots<0 or bytes_budget<0:
        raise ValueError("invalid budget")
    candidates=tuple(candidates)
    if len(candidates)>MAX_CARDS:raise ValueError("too many cards")
    invalid={}
    full={}
    seen=set()
    protected={r for refs in allowed.values() for r in refs}
    for card in candidates:
        ident=card.get("id") if type(card) is dict else None
        if not _label(ident):raise ValueError("invalid card identity")
        if ident in seen:raise ValueError("duplicate candidate ID")
        seen.add(ident)
        try:
            packed=_normalize(card)
            refs=set(card["refs"])
            if not refs<=allowed.get(_scope(card["scope"]),()) or not _presentation_safe(card,protected):
                raise ValueError("ineligible")
        except (ValueError,TypeError,OverflowError):
            invalid[ident]="ineligible"
            continue
        full[ident]=json.loads(packed)
    used=sorted({r for c in full.values() for r in c["refs"]})
    if len(used)>MAX_REFS:raise ValueError("too many evidence refs")
    mapping={}
    counter=0
    for ref in used:
        alias="~"+_base36(counter)
        counter+=1
        while alias in protected:
            alias="~"+_base36(counter)
            counter+=1
        mapping[ref]=alias
    cards=[]
    for card in full.values():
        clone=dict(card)
        clone["refs"]=[mapping[r] for r in card["refs"]]
        cards.append(clone)
    board=select(wait_age or {},cards,trusted_refs=set(mapping.values()),slots=slots,
                 bytes_budget=bytes_budget,lane_age=lane_age,presented=presented)
    board["decisions"].update(invalid)
    bj,fj,aj=_json(board),_json(full),_json(mapping)
    return CompactSelection(bj,fj,aj,generation,_digest(bj,fj,aj,generation,bytes_budget),
                            bytes_budget)


def _valid(selection):
    return (type(selection) is CompactSelection and
            selection._integrity==_digest(selection._board_json,selection._full_json,
                                         selection._aliases_json,selection.generation,
                                         selection.budget))


def public_cards(selection):
    """Only native selected cards (no host alias table or diagnostics)."""
    if not _valid(selection):raise ValueError("invalid proof")
    board=selection.board
    cards=[c for b in board["broadcasts"] for c in b["cards"]]
    if charge(cards)>selection.budget:raise ValueError("capacity")
    return cards


def resolve_selected(selection, compact_card, *, current_scope, allowed_by_scope,
                     current_generation, current_card):
    """Resolve using a fresh trusted host reconstruction, never model authority."""
    try:
        if not _valid(selection) or selection.generation!=current_generation:
            raise ValueError("stale generation")
        if type(compact_card) is not dict or not any(
                _json(compact_card)==_json(x) for x in public_cards(selection)):
            raise ValueError("not elected")
        ident=compact_card["id"]
        full=json.loads(selection._full_json)[ident]
        if _scope(current_scope)!=_scope(full["scope"]):
            raise ValueError("scope")
        if _normalize(current_card)!=_json(full):
            raise ValueError("changed current card")
        allowed=_authority(allowed_by_scope)
        if not set(full["refs"])<=allowed.get(_scope(current_scope),()):
            raise ValueError("stale source")
        aliases=json.loads(selection._aliases_json)
        if compact_card["refs"]!=[aliases[r] for r in full["refs"]]:
            raise ValueError("changed aliases")
        if len(set(aliases.values()))!=len(aliases):
            raise ValueError("alias collision")
        return Resolution("selected",full)
    except (ValueError,TypeError,KeyError,OverflowError,AttributeError):
        return Resolution("denied")
