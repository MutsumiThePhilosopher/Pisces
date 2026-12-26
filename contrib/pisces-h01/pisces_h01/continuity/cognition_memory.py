"""Bounded read-only recall proposals. This layer cannot authorize source reads."""
from __future__ import annotations

import math
from pathlib import Path
import unicodedata

from .association import terms as lexical_terms
from ..codec import Fault, Rejected

MAX_RECORDS = 96
MAX_PAGES = 2
MAX_LINKS = 8
MAX_SOURCE_CHARS = 4096
MAX_PREVIEW_BYTES = 2048
MAX_LINKED = 2
MULTIHOP_EXCERPT = 380
MULTIHOP_LINKED = 3
POLARITIES = {"supports", "challenges", "related"}
MODES = {"current", "historical"}
STATUSES = {"active", "tentative", "contested", "revised", "revoked", "unknown", "superseded"}
NON_CURRENT = {"revoked", "unknown", "superseded"}


def _norm(value):
    return unicodedata.normalize("NFKC", value).casefold()


def _identity(item):
    if not isinstance(item, dict):
        return None
    ref, kind = item.get("ref"), item.get("kind")
    return (ref, kind) if isinstance(ref, str) and isinstance(kind, str) and (
        0 < len(ref) <= 128 and 0 < len(kind) <= 64) else None


def _preview(record, cap=MAX_PREVIEW_BYTES):
    # Preserve the source ref even when only an excerpt fits this proposal.
    raw = record["text"].encode()
    return dict(ref=record["ref"], kind=record["kind"],
                status=record.get("status", "active"),
                excerpt=raw[:cap].decode(errors="ignore"),
                truncated=len(raw) > cap,
                **({"thread_ref":record["thread_ref"]} if record["kind"]=="intention" else {}))


def _embed(encoder, texts):
    if encoder is None:
        return ()
    try:
        values = list(encoder(tuple(texts)))
        if len(values) != len(texts):
            return ()
        vectors = [tuple(float(x) for x in row) for row in values]
        if not vectors or not vectors[0] or len(vectors[0]) > 4096:
            return ()
        d = len(vectors[0])
        if any(len(v) != d or not all(math.isfinite(x) for x in v) for v in vectors):
            return ()
        return tuple(tuple(x/n for x in v) if (n := math.hypot(*v)) else tuple(0 for _ in v)
                     for v in vectors)
    except (Fault, Rejected):
        # Authority/integrity failures are not optional adapter errors.
        raise
    except (OSError, RuntimeError, ValueError, TypeError, OverflowError, IndexError, KeyError):
        # A failed encoder is a lexical fallback, not permission to retry remotely.
        return ()


def load_local_encoder(directory):
    """Optional sentence-transformers adapter; existing local model files only."""
    directory = Path(directory).resolve(strict=True)
    if not directory.is_dir():
        raise ValueError("local encoder directory required")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(directory), device="cpu", trust_remote_code=False,
                                local_files_only=True)
    return lambda texts: model.encode(list(texts), show_progress_bar=False)


def _activation(record, now):
    # ACT-R-inspired age/use term, deliberately too small to create a match.
    when = record.get("when")
    if type(when) is not int or type(now) is not int or not (0 <= when <= now):
        return 0.0
    age_hours = (now-when)/3_600_000
    uses = record.get("accessed", 0)
    uses = max(0,min(12,uses)) if type(uses) is int else 0
    return min(.04, .03 * (1 + age_hours)**-.5 + .004 * math.log1p(uses))


def propose(records, query, *, authorize, encoder=None, now=None, limit=6, mode="current",
            hops=1, pages=1, related_navigation=False):
    """Read bounded caller-selected pages and return globally ranked bundles.

    Records are dictionaries: ref, kind, text; optional status, links (a list
    of typed ref dictionaries), when (milliseconds), accessed (use count).
    Caller must project statuses from the verified current source/claim state.
    In historical mode revoked/superseded records remain explicitly labelled.
    The pure encoder sees at most 96 approved records plus the query per call.
    A failed page disables dense scoring for the whole query; typed links
    can cross pages. The default API still consumes at most 96 records.
    Each bundle contains seed, linked excerpts, and match reasons; no text here
    can grant permission, modify memory, or turn an interpretation into a fact.
    Two-hop traversal requires a typed, currently authorized bridge on each
    intermediate record. Challenges are shown but never traversed.
    An archive reader can opt in to one separate navigation document via
    two related edges when the bundle has a free document slot.
    """
    if (mode not in MODES or type(query) is not str or not query.strip()
            or len(query) > 512 or type(limit) is not int or not 1 <= limit <= 6
            or type(hops) is not int or hops not in (1, 2)
            or type(pages) is not int or not 1 <= pages <= MAX_PAGES
            or type(related_navigation) is not bool
            or related_navigation and (mode != "current" or hops != 2)):
        raise ValueError("invalid memory query")
    whole = _norm(query).strip()
    words = whole.split()
    near = lexical_terms(whole)
    entries = {}
    from itertools import islice
    for record in islice(records, MAX_RECORDS*pages):
        key = _identity(record)
        if not key or key in entries or not authorize(*key):
            continue
        status = record.get("status", "active")
        if status not in STATUSES or (mode == "current" and status in NON_CURRENT):
            continue
        if isinstance(record.get("text"), str) and record["text"].strip():
            entries[key] = record
    if not entries:
        return []
    prepared = [(key, _norm(record["text"][:MAX_SOURCE_CHARS])) for key, record in entries.items()]
    similarities = {}
    if encoder is not None:
        dimension = None
        for start in range(0,len(prepared),MAX_RECORDS):
            page=prepared[start:start+MAX_RECORDS]
            # A later page does not send text that has meanwhile lost scope.
            if pages>1:
                page=[(key,value) for key,value in page if authorize(*key)]
            if not page:
                continue
            vectors=_embed(encoder,[whole,*(value for _,value in page)])
            if not vectors or dimension is not None and len(vectors[0])!=dimension:
                similarities.clear()
                break
            dimension=len(vectors[0])
            similarities.update((key,math.fsum(a*b for a,b in zip(vectors[0],vector)))
                                for (key,_),vector in zip(page,vectors[1:],strict=True))
    ranked = []
    for key, value in prepared:
        reasons = []
        exact = all(word in value for word in words)
        shared = near & lexical_terms(value)
        if exact:
            reasons.append("exact")
        elif len(shared) >= 2 or any(len(x) >= 8 for x in shared):
            reasons.append("lexical_association")
        similarity = similarities.get(key,0.0)
        if similarity >= .35:
            reasons.append("dense")
        if not reasons:
            continue
        lexical = 1.0 if exact else min(.78, .62 + .025*len(shared)) if "lexical_association" in reasons else 0.0
        score = max(lexical, max(0,similarity)*.9 if "dense" in reasons else 0.0)
        ranked.append((score+_activation(entries[key],now),key,reasons))
    ranked.sort(key=lambda item:(-item[0],item[1]))

    result = []
    for _, key, reasons in ranked:
        if len(result)==limit:
            break
        if not authorize(*key):
            continue
        record = entries[key]
        targets, paths = [], []
        # Distinct typed rows at the same signed revision are not two
        # independent sources. Exclude repeated revisions on both paths.
        seen = {key[0]}

        def extend(origin, edges, *, depth, cap, bridge=None):
            for edge in edges[:MAX_LINKS] if isinstance(edges,(list,tuple)) else ():
                if len(targets) >= cap:
                    break
                target = _identity(edge)
                if not target or target[0] in seen or target not in entries or not authorize(*target):
                    continue
                polarity = edge.get("relation", "related")
                if type(polarity) is not str or polarity not in POLARITIES or (depth == 2 and polarity != "supports"):
                    continue
                targets.append(target)
                seen.add(target[0])
                paths.append(dict(source=origin[0],target=target[0],hop=depth,
                                  relation=polarity,**({"via_claim":bridge[0]} if bridge else {})))
                yield target, polarity

        direct = list(extend(key, record.get("links",()), depth=1,cap=MAX_LINKED))
        if hops == 2 and mode == "current":
            for mid, polarity in direct:
                middle = entries[mid]
                bridge = _identity(middle.get("bridge"))
                # Only an explicit support relation can be expanded. The
                # companion impression must belong to the SAME revision
                # and have survived independent status and scope checks.
                if (polarity != "supports" or bridge != (mid[0], "impression")
                        or bridge not in entries or not authorize(*mid) or not authorize(*bridge)):
                    continue
                list(extend(mid, entries[bridge].get("links",()), depth=2,
                            cap=min(len(targets)+1,MULTIHOP_LINKED),bridge=bridge))
                if any(path["hop"] == 2 for path in paths):
                    break
        navigation = None
        if related_navigation and len(direct) == len(targets) == 1:
            middle, relation = direct[0]
            edges = entries[middle].get("links", ())
            if relation == "related" and authorize(*middle) and isinstance(edges, (list, tuple)):
                for edge in edges[:MAX_LINKS]:
                    target = _identity(edge)
                    if (target and target[0] not in seen and edge.get("relation") == "related"
                            and target in entries and authorize(*target)):
                        navigation = middle, target
                        break
            if not authorize(*key) or not authorize(*middle):
                continue
            if navigation and not authorize(*navigation[1]):
                navigation = None
        # One slot is reserved for a bridge result; do not evict either
        # direct source. A compact excerpt leaves room for the complete path
        # in the native attention card, without upgrading cite permission.
        cap = MULTIHOP_EXCERPT if navigation or any(path["hop"]==2 for path in paths) else MAX_PREVIEW_BYTES
        bundle=dict(seed=_preview(record,cap),
                    linked=[_preview(entries[target],cap) for target in targets],match=reasons)
        if paths and hops==2:
            bundle["paths"]=paths
        if navigation:
            middle, target = navigation
            bundle["navigation"] = dict(via=dict(ref=middle[0], kind=middle[1]),
                                        document=_preview(entries[target], cap),
                                        relation="related", evidence=False)
        result.append(bundle)
    return result
