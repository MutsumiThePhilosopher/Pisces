"""Host-only order preservation for chat archives with coarse/equal timestamps.

Uses only trusted exact bytes already admitted. Sequence is source row order,
not an inferred sub-second arrival time. Does not expose review-only or
unselected conversation text and does not create a second durable fact source.
"""
import hashlib,json
from .chat_ingest import Admitted,source_ref

def ordered_view(data:bytes,admitted:Admitted,as_of:str):
    if type(admitted) is not Admitted or type(data) is not bytes:
        raise ValueError("admitted exact archive required")
    if hashlib.sha256(data).hexdigest()!=admitted.grant.archive_sha256:
        raise ValueError("archive bytes differ from admitted grant")
    metadata,raw=admitted.view(as_of)
    refs={m.ref for m in metadata}
    sequence={}
    for i,line in enumerate(data.splitlines()):
        if not line.strip():continue
        row=json.loads(line)
        ref=source_ref(row["corpus"],row["conversation"],row["message_id"])
        if ref in refs and ref not in sequence:
            sequence[ref]=i
    if set(sequence)!=refs:
        raise ValueError("admitted source coordinates missing")
    ordered=tuple(sorted(metadata,key=lambda m:(m.available_at,sequence[m.ref])))
    cognitive=dict(raw)
    return ordered,tuple((m.ref,cognitive[m.ref]) for m in ordered if m.ref in cognitive)
