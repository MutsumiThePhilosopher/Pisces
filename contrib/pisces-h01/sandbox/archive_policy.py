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


IMAGE="archive-image"
IMAGE_SCHEMA="pisces.storage.image/1"
IMAGE_BYTES=256*1024*1024
IMAGE_FILES=65536


def image(base,guard=None):
    """Both approvals are outside the mounted HOME. Neither grants any runtime rights."""
    path=base/IMAGE
    if not os.path.lexists(path):
        return False
    if guard is None:
        guard=parse(private(base/"guard").read_bytes(),2048)
    grant=fields(parse(private(path).read_bytes(),1024),("schema","guard","capacity","files","bytes","at"))
    require(limit(base,guard)==EXTENDED and grant["guard"]==hashed(guard)
            and grant["schema"]==IMAGE_SCHEMA and type(grant["at"]) is int and grant["at"]>0
            and all(type(grant[k]) is int and grant[k]==expected for k,expected in
                    (("files",IMAGE_FILES),("bytes",IMAGE_BYTES),("capacity",EXTENDED))),
            "image_scope")
    return True


def room(base,*,wide=False):
    """Bound space before a new stage. A low disk stops admission, never deletes old data."""
    maximum=IMAGE_BYTES if wide else vault.MAX_BYTES
    require(shutil.disk_usage(base).free>=maximum*4,"storage_margin")
    if wide:
        fs=os.statvfs(base)
        require(not fs.f_files or fs.f_favail>=4*IMAGE_FILES,"inode_margin")


def approve_image(base,guard,report):
    """Caller already holds the writer lock and replayed the latest paused checkpoint."""
    require(personal(base) and limit(base,guard)==EXTENDED and report["ready"]
            and report["personal"] and report["guard_digest"]==hashed(guard)
            and not report["pending_periods"] and not report["old_incomplete"]
            and report["generation"]==vault.generation(base/"checkpoints",EXTENDED)
            and 0<report["generation"]<EXTENDED,"image_scope")
    wide=image(base,guard)
    room(base,wide=True)
    if not wide:
        form=dict(schema=IMAGE_SCHEMA,guard=hashed(guard),capacity=EXTENDED,
                  at=millis(),files=IMAGE_FILES,bytes=IMAGE_BYTES)
        write_private(base/IMAGE,canonical(form).encode())
        vault.sync_dir(base)
    require(image(base,guard),"image_write")
    return dict(ok=True,mode="storage-image",already=wide,limit=EXTENDED,files=IMAGE_FILES,
                bytes=IMAGE_BYTES,existing=report["generation"],deleted=0,new_checkpoints=0,
                automatic_resume=False,started=False,calls=0,effects=0)
