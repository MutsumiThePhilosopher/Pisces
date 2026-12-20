"""Reference token counts for the managed path, including the provider-facing wrappers.

Pure Python for the sealed -IS interpreter. The tables are data, never pickles
or model code. These encodings are proxies until calibrated against a live
model revision. Nothing here estimates money or authorizes a larger grant.
"""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
from hashlib import sha256
from heapq import heappop,heappush
from pathlib import Path
import re
import unicodedata
import zlib

from .codec import canonical, require

K=1024
MIB=K*K
TARGET=512*K
# An explicit per-backend target in tokens. The 512 Ki-token profile remains
# available for exact replay and for separately authorized measurements.
TERRA_TARGET=400_000
# A previously rendered target must remain readable without changing its digest.
TERRA_PROFILES=(TERRA_TARGET,470_000)
TARGETS=(128*K,256*K,TARGET)
# Independent parser resources. The logical check always includes the output.
INPUT_FRAME=16*MIB
OUTER_FRAME=32*MIB
FIELD=8*MIB
OUTPUT_FRAME=2*MIB
PROTOCOL_ROWS=131072
VERSION="pisces.context/1"
TABLES={
    "codex":("o200k","bac143fe7fe950090c6e4ed9a2f80de5412a92495758b52becbbe5a7eea25ecb",199998),
    "deepseek":("flash","802911d019edbf1df04a4468e30a47c4034dd9c8766e976236a3c2cb8cedd4e3",127741)
}


@lru_cache(maxsize=1)
def categories():
    """Unicode properties using the same Unicode version as this interpreter."""
    ranges={}
    prev=None
    start=0
    for i in range(0x110001):
        cat=unicodedata.category(chr(i)) if i<0x110000 else None
        if cat!=prev:
            if prev and prev[0] in "LMNPS":
                value=re.escape(chr(start))
                if i-1>start:
                    value+="-"+re.escape(chr(i-1))
                ranges.setdefault(prev,[]).append(value)
            start=i
            prev=cat
    return {k:"".join(v) for k,v in ranges.items()}


def patterns(provider):
    def group(*classes):
        return "".join(v for k,v in categories().items() if k in classes or k[0] in classes)
    let=group("L")
    number=group("N")
    if provider=="deepseek":
        symbols=group("P","S")
        split=re.compile(rf"[{number}]{{1,3}}|[一-龥ぁ-ゟァ-ヿ]+")
        body=(r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_{}|~\x60][A-Za-z]+"""
              +rf"|[^\r\n{let}{symbols}]?[{let}{group('M')}]+| ?[{symbols}]+[\r\n]*"
              +r"|\s*[\r\n]+|\s+(?!\S)|\s+")
    else:
        split=None
        upper=group("Lu","Lt","Lm","Lo","M")
        lower=group("Ll","Lm","Lo","M")
        end=r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        body=(rf"[^\r\n{let}{number}]?[{upper}]*[{lower}]+{end}"
              +rf"|[^\r\n{let}{number}]?[{upper}]+[{lower}]*{end}"
              +rf"|[{number}]{{1,3}}| ?[^\s{let}{number}]+[\r\n/]*"
              +r"|\s*[\r\n]+|\s+(?!\S)|\s+")
    return split,re.compile(body)


@lru_cache(maxsize=2)
def table(provider):
    label,digest,expected=TABLES[provider]
    path=Path(__file__).resolve().parents[1]/"meter"/(label+".bpe.z")
    require(path.stat().st_size<2*MIB,"meter_resource")
    unpack=zlib.decompressobj()
    data=unpack.decompress(path.read_bytes(),2*MIB)
    require(unpack.eof and not unpack.unused_data and sha256(data).hexdigest()==digest,"meter_data")
    deep=provider=="deepseek"
    index=0
    ranks={}
    while index<len(data):
        size=data[index]
        left=data[index+1] if deep else 0
        index+=1+deep
        ranks[data[index:index+size]]=len(ranks)*256+left
        index+=size
    require(len(ranks)==expected and index==len(data),"meter_table")
    return ranks,patterns(provider)


def merge_count(raw,ranks):
    """Rank-ordered byte-pair merging, ties resolved left to right."""
    n=len(raw)
    if n<=1 or raw in ranks:
        return int(bool(n))
    if n>16384:
        # Bound the heap even for pathological single 'words'. No text
        # is changed on the wire. This contributes to estimate uncertainty.
        i=total=0
        # Never split a Unicode scalar. Adjacent identical full blocks are
        # common for whitespace, source separators and repeated fragments.
        last=None
        while i<n:
            end=min(n,i+15*K)  # divisible by 3, 4 and common repeated token sizes
            while end<n and raw[end]&0xc0==0x80:
                end-=1
            block=raw[i:end]
            if block!=last:
                size=merge_count(block,ranks)
                last=block
            total+=size
            i=end
        return total
    left=list(range(-1,n))
    right=list(range(1,n+2))
    queue=[]
    def pair(i):
        if i<0:
            return
        j=right[i]
        if j>=n:
            return
        end=right[j]
        rank=ranks.get(raw[i:end])
        if rank is not None and (not rank%256 or rank%256==j-i):
            heappush(queue,(rank,i,j,end))
    for i in range(n-1):
        pair(i)
    remaining=n
    while queue:
        _,i,j,end=heappop(queue)
        if right[i]!=j or right[j]!=end:
            continue
        right[i]=end
        right[j]=-1
        left[end]=i
        remaining-=1
        pair(left[i])
        pair(i)
    return remaining


def count(text,provider):
    """Encode ordinary text, never interpreting special tokens as controls."""
    ranks,(split,word)=table(provider)
    memo={}
    def piece(s):
        cost=memo.get(s)
        if cost is None:
            cost=merge_count(s.encode(),ranks)
            if len(memo)<32768 and len(s)<=160:
                memo[s]=cost
        return cost
    def section(begin,end):
        # A Split(Isolated) pre-tokenizer keeps a run of unmatched scalars
        # together, e.g. consecutive joiners in mixed scripts.
        total=0
        prev=begin
        for m in word.finditer(text,begin,end):
            if m.start()>prev:
                total+=piece(text[prev:m.start()])
            total+=piece(m[0])
            prev=m.end()
        if prev<end:
            total+=piece(text[prev:end])
        return total
    if not split:
        return section(0,len(text))
    result=pos=0
    for found in split.finditer(text):
        result+=section(pos,found.start())+piece(found[0])
        pos=found.end()
    return result+section(pos,len(text))


class Meter:
    """Only digests and numbers live between calls. No prompt cache of our own."""
    def __init__(self,provider):
        self.provider=provider
        self.entries=OrderedDict()

    def text(self,text):
        if not text:
            return 0
        key=sha256(text.encode()).digest()
        if key not in self.entries:
            self.entries[key]=count(text,self.provider)
            if len(self.entries)>4096:
                self.entries.popitem(last=False)
        return self.entries[key]

    def message(self,message):
        # Count the actual decoded content. A quoted JSON tool argument
        # remains text. HTTP transport escapes are not a second conversation.
        total=self.text(message["content"])
        if message.get("reasoning_content"):
            total+=self.text(message["reasoning_content"])
        if message.get("tool_calls"):
            total+=self.text(canonical(message["tool_calls"]))
        if message.get("tool_call_id"):
            total+=self.text(message["tool_call_id"])
        return total

    def flash(self,payload):
        messages=payload["messages"]
        total=sum(self.message(m) for m in messages)
        if payload.get("tools"):
            total+=self.text(canonical(payload["tools"]))
        return total,len(messages)

    def terra(self,base,text,schema=None):
        return (self.text(base)+self.text(text)+
                (self.text(canonical(schema)) if schema else 0)),1


def allowance(target,provider,received,measured,parts,*,verified=None):
    """Total context including output, protocol and an explicit uncertainty reserve."""
    require(type(target) is int and provider in TABLES and
            (target in TARGETS or provider=="codex" and target in TERRA_PROFILES),"capacity_profile")
    require(verified is None or type(verified) is int and verified>0,"provider_window")
    require(all(type(n) is int and n>=0 for n in (received,measured,parts)),"capacity_measure")
    effective=min(target,verified) if verified is not None else target
    # Count the role/boundary markers not present in content. The client and
    # tokenizer reserve is separate from the tool schema already counted.
    framing=(4096 if provider=="codex" else 512)+8*parts
    uncertainty=(measured+49)//50
    room=effective-received-framing-uncertainty
    return dict(version=VERSION,target_tokens=target,verified_window_tokens=verified,
                effective_tokens=effective,encoding=TABLES[provider][0],estimated=True,
                input_tokens=measured,reserved_output_tokens=received,framing_tokens=framing,
                uncertainty_tokens=uncertainty,input_room_tokens=room,
                safe_total_tokens=measured+received+framing+uncertainty,
                fits=measured<=room)
