"""Provider-independent cursor over the exact classified native history."""
from ...codec import hashed


def native_delta(entries, prior, *, same_segment):
    checks = [(hashed(m), len(m['content'])) for m in entries]
    if not same_segment:
        return entries, checks
    skip = 0
    for old, current in zip(prior, checks):
        if old != current:
            break
        skip += 1
    fresh = entries[skip:]
    if skip == len(prior)-1 and fresh and fresh[0]['role']=='user':
        match, size = prior[skip]
        body = fresh[0]['content']
        if body[size:].startswith('\n---\n') and hashed(dict(fresh[0],content=body[:size]))==match:
            fresh = [dict(fresh[0],content=body[size+5:]), *fresh[1:]]
    return fresh, checks
