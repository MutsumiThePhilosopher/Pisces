"""A narrow return channel for deliberate reinspection of a heard interval.

Part of the single operation slot. It can only name an existing observation,
never supply new audio, choose a device, or play a sound on the computer.
"""
import time

from .av_assets import RATE,REVIEW
from .av_state import DERIVED
from .trajectory import stamp


def prepare(log,ref,stream):
    item = log.history.available(ref,stamp())
    if item is None or item.speaker!=DERIVED:
        raise ValueError("需要可用的声学或话语依据")
    row = log.read(ref)
    if row["kind"] not in ("acoustic","transcript") or row["capture_source"]!=stream:
        raise ValueError("需要当前声源的一段实际声音")
    if time.time()-row["captured"]+(row["end"]-row["start"])/RATE>=45.:
        raise ValueError("原始音频已超出缓冲")
    return {k:row[k] for k in ("capture_source","channel","start","end","captured")}


class Request:
    def __init__(self,issued,bound):
        self.start = time.monotonic()
        self.sent = issued["issued"]
        self.intent = dict(bound,effect=issued["id"])
        self.report = None

    def match(self,stream,row,uid):
        if self.report or self.intent["capture_source"]!=stream:
            return
        if any(row.get(k)!=v for k,v in self.intent.items() if k!="capture_source"):
            return
        if row["kind"]=="inspection" and row.get("encoder")==REVIEW:
            self.stop("confirmed",dict(区间依据=uid,同一段缓冲复听=row["text"],解码器=REVIEW,
                                  未确认说话人及内容=True))
        elif row["kind"]=="skipped" and row["worker"]=="review":
            self.stop("failed",dict(reason=row["reason"]))

    def stop(self,status,info):
        self.report = dict(tool="listen",effect=self.intent["effect"],source="buffer-review/1",
                       status=status,result=info,picture=None,actual_start=self.sent,
                       actual_end=stamp(),cost=None)

    def take(self,closed=False):
        if not self.report and (closed or time.monotonic()-self.start>14.):
            self.stop("failed",dict(reason="closed" if closed else "expired_or_disconnected"))
        return self.report


def attend(log,attention,stream,author,*,busy=False):
    """Use only the already heard interval selected by internal attention.

    This is in-memory reinspection of the authorized output buffer. It
    neither grants the desktop effect lease nor reopens an expired tap.
    The relay deduplicates the wire identifier, as for older inspections.
    """
    from .conjecture import digest
    if not attention:
        return None
    ref = attention["source"]
    event = log.history.available(ref,stamp())
    if not event or event.speaker!=DERIVED or log.read(ref)["kind"] not in ("acoustic","transcript"):
        return None
    if busy:
        attention["hearing"] = "busy"
        return None
    try:
        sample = prepare(log,ref,stream)
    except ValueError:
        attention["hearing"] = "outside-current-buffer"
        return None
    issued = dict(id="effect:"+digest(["attention",author,ref,sample]),issued=stamp())
    job = Request(issued,sample)
    job.ref,job.author = ref,author
    attention.update(hearing="requested",review=issued["id"])
    return job
