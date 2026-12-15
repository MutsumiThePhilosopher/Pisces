"""Keep the sensor inputs, remembered evidence and self-directed gaze aligned.

Attention within the working set belongs to the language model. The
controller records sources and obeys any explicit request for more detail.
"""
from . import av_interests


class Focus:
    def __init__(self,log=None):
        self.log = log
        self.pending = None

    def bound(self,snapshot):
        if (self.pending and snapshot.get("directed_by")==self.pending["author"]):
            self.pending = None

    def considered(self,row,uid=None):
        if row.get("attention") and uid and not row["request"].get("done"):
            self.pending = dict(row["attention"],author=uid)
        elif row["request"].get("done"):
            self.pending = None

    def resume(self,now,shape=None):
        return av_interests.region(self.pending,self.log,now,shape)

    def allocate(self,snap,frames):
        if not snap.get("perception"):
            return frames
        from .working_memory import select_for_model
        match = snap.pop("overlap_bid",None)
        if snap.get("images"):
            return frames
        request = self.pending
        if request and request["at"]<=snap["when"] and (self.log is None or
                all(self.log.history.available(k,snap["when"])
                    for k in (request["author"],request["source"]))):
            snap["directed_by"] = request["author"]
            label = lambda uid:select_for_model(None,snap,None,uid,{})["ref"]
            observed = next((f for f in frames if request.get("rect") and
                f.get("area",{}).get("rect")==request["rect"] and
                f["area"].get("shape")==request.get("shape")),None)
            snap["directed"] = dict(本人此前指定=label(request["author"]),
                当时依据=label(request["source"]),当时范围=request.get("rect"),
                本次同范围实拍=label(observed["source"]) if observed else None,
                同范围画面像素一致=(observed["view"]==request["view"] if observed else None))
            if observed:
                return frames
        if match:
            # Paired observations preserve their temporal order. Only the
            # second view is admissible as current physical guidance.
            snap["overlap"] = match
            snap.pop("panorama",None)
            snap["detail"] = dict(ref=match["current"],rect=match["rect"],
                                  shape=match["shape"],when=match["now"])
            snap["default_refs"] = list(dict.fromkeys([
                match["current"],match["old"],*snap["default_refs"]]))[:10]
        return frames


def register(snap,frames):
    positions = {}
    for n,frame in enumerate(frames,1):
        area = frame.get("area") or frame.get("context")
        if area and area.get("shape") and area.get("rect"):
            positions[str(n)] = dict(rect=area["rect"],shape=area["shape"])
    if positions:
        snap["positions"] = positions
