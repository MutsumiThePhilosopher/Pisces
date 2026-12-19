"""Slot-bound, write-once storage authorization. Never changes a compute or send grant."""
from __future__ import annotations

import os
import shutil

from pisces_h01.codec import canonical, fields, hashed, millis, parse, require
from pisces_h01.config import private, write_private
from . import vault

EXTENDED=96
POLICY="archive-capacity"
SCHEMA="pisces.storage/1"


def personal(base):
    return os.path.lexists(base.parent/(base.name+".interval"))


def limit(base,guard):
    path=base/POLICY
    private_slot=personal(base)
    if not os.path.lexists(path):
        return vault.WAKE_CHECKPOINTS if private_slot else vault.MAX_CHECKPOINTS
    policy=fields(parse(private(path).read_bytes(),1024),("schema","guard","capacity","at","original"))
    require(private_slot and policy["guard"]==hashed(guard) and policy["schema"]==SCHEMA
            and policy["capacity"]==EXTENDED and policy["original"]==vault.WAKE_CHECKPOINTS
            and type(policy["at"]) is int and 0<policy["at"],"capacity_scope")
    return EXTENDED


def approve(base,guard):
    """Always under the same exclusive slot guard. No snapshot or trajectory writes."""
    require(personal(base),"private_slot_only")
    old=limit(base,guard)
    seq=vault.generation(base/"checkpoints",old)
    require(seq and old in (vault.WAKE_CHECKPOINTS,EXTENDED),"capacity_scope")
    if old!=EXTENDED:
        form=dict(schema=SCHEMA,guard=hashed(guard),capacity=EXTENDED,at=millis(),original=old)
        write_private(base/POLICY,canonical(form).encode())
        vault.sync_dir(base)
    require(limit(base,guard)==EXTENDED,"capacity_write")
    return dict(ok=True,mode="storage",previous=old,limit=EXTENDED,existing=seq,
                remaining=EXTENDED-seq,deleted=0,new_checkpoints=0,automatic_resume=False,
                started=False,calls=0,effects=0)


def room(base):
    """Bound space before a new stage. A low disk stops admission, never deletes old data."""
    require(shutil.disk_usage(base).free>=vault.MAX_BYTES*4,"storage_margin")
