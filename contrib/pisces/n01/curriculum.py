"""One impression per history, queried for BOTH versions. No extra channel for facts."""
import random
from dataclasses import replace

from .schedule import ASK, FORMS, IDENTITIES, SUFFIX, make


CUES = dict(listed=SUFFIX,unlisted="请只写星期几。",reversed="只答周五或周三。")


def variant(row,treatment):
    if not row.question.endswith(SUFFIX):
        raise ValueError("unexpected question form")
    return replace(row,question=row.question.removesuffix(SUFFIX)+CUES[treatment])


def paired(seed,steps):
    rng = random.Random(seed)
    for step in range(steps):
        name,form,questions = [rng.choice(pool["fit"]) for pool in (IDENTITIES,FORMS,ASK)]
        flip = [rng.randrange(2),rng.randrange(2)]
        examples = [(i//2,i%2) for i in range(4)]
        rng.shuffle(examples)
        treatment = ("unlisted","listed","unlisted","reversed")[step%4]
        yield tuple([variant(make(name,form,questions,old,new,q,flip[q]),treatment)
                     for old,new in examples] for q in (0,1))


def shared_answers(model,pipe,groups):
    """The same bottleneck must support two independently asked questions."""
    first,second = groups
    if [c.notice for c in first]!=[c.notice for c in second]:
        raise ValueError("unpaired events")
    state = pipe.write(model,model.initial(len(first)),[c.notice for c in first]).submitted
    from .learning import question
    return [question(model,pipe,state,[c.question for c in rows],[c.options for c in rows]) for rows in groups]
