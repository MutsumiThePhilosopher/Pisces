"""Native image changes following real operations, with spatial and temporal bounds.

A global pixel change need not intersect the area under scrutiny. Time
spent, cursor displacement, and local visual changes remain independent.
A blink cannot establish an effect. Even a large change is not a label.
"""
from PIL import ImageChops

from . import visual_memory as memory


def difference(previous,current,offset=(0,0),rect=None):
    """Count exact RGB disagreements, never average a tiny change away."""
    if previous.size!=current.size or previous.mode!="RGB" or current.mode!="RGB":
        raise ValueError("unaligned observation")
    left,top = offset
    delta = ImageChops.difference(previous,current)
    red,green,blue = delta.split()
    mask = ImageChops.lighter(red,ImageChops.lighter(green,blue))
    extent = mask.getbbox()
    changed = mask.width*mask.height-mask.histogram()[0]
    summary = dict(变动像素=changed,总像素=mask.width*mask.height)
    if extent:
        x,y,r,b = extent
        summary["变化外框"] = [left+x,top+y,r-x,b-y]
    if rect:
        a,b,w,h = rect
        x,y = a-left,b-top
        if 0<=x<x+w<=mask.width and 0<=y<y+h<=mask.height:
            patch = mask.crop((x,y,x+w,y+h))
            summary["原关注区内变动像素"] = w*h-patch.histogram()[0]
            summary["原关注区像素"] = w*h
    return summary


def comparable(row):
    return (row["tool"] in ("mouse","look","keys") and row.get("status")=="confirmed"
            and row.get("picture") and row["result"].get("current_at_capture"))


def sample(log,uid,last,image,previous,area,now,name):
    if not comparable(last):
        return None
    current = last["result"]
    for other in reversed(previous[-12:]):
        if other==uid:
            continue
        prior = log.read(other)
        if not comparable(prior):
            continue
        recorded = prior["result"]
        dt = current["observed"]-recorded["observed"]
        if dt<=0 or dt>600 or current["shape"]!=recorded["shape"]:
            return None
        if (current["box"]!=recorded["box"] or not log.history.available(other,now)
                or current.get("raster_source")!=recorded.get("raster_source")):
            continue
        before = memory.retrieve(log.db,prior["picture"])
        diff = difference(before,image,current["box"][:2],area)
        diff.update(较早回执=name(other),当前回执=name(uid),实拍间隔秒=round(dt,2))
        return diff
    return None


def foreground(log,eye,latest,now,name):
    """Report one time-stamped foreground observation, never an input grant."""
    from .x_foreground import check_window
    from .av_coverage import VIDEO_REPORT
    at = now/1e6
    row = getattr(eye,"foreground",None)
    current = None
    boundary = 0.
    if not getattr(eye,"restored",False) and not getattr(eye,"recorded",True):
        last = getattr(eye,"last",None) or {}
        if (row and eye.freshness.summary(at,None)["live"]
                and log.history.available(row["uid"],now)):
            current = row["uid"],row
        else:
            boundary = last.get("acquired",0.)
    if latest and log.history.available(latest,now):
        receipt = log.read(latest)
        result = receipt.get("result") or {}
        if receipt.get("tool") in ("keys","mouse","look"):
            other = result.get("foreground")
            measured = result.get("observed",0.)
            if (other and receipt.get("picture") and result.get("current_at_capture")
                    and measured>=boundary):
                check_window(other,measured)
                if not current or other["sampled"]>current[1]["sampled"]:
                    current = latest,other
            elif current and (measured or receipt.get("arrived",0)/1e6)>current[1]["sampled"]:
                current = None
    if not current:
        return None
    ref,v = current
    age = at-v["sampled"]
    if not -2.<=age<=max(10.,2*VIDEO_REPORT)+2.:
        return None
    return dict(依据=name(ref),采样秒=v["sampled"],距今秒=round(age,3),版本=v["version"],
        活跃窗口=v["active"] or None,前台标题=v["title"],键盘焦点=v["focus"],
        焦点位置={"none":"无","pointer":"跟随指针","self":"活跃窗口本身","child":"活跃窗口内",
                   "outside":"活跃窗口外","unknown":"关系未知"}[v["relation"]],
        来源=["_NET_ACTIVE_WINDOW",v["property"],"GetInputFocus"],
        范围="拍摄时的 X11 窗口信息，标题来自程序，不证明可输入或获授权")


def measured_pointer(log,eye,latest,now):
    """The newest *measurement* may be a partial receipt, never an old intention.

    If the newest observation lacks a position, do not resurrect another
    frame's coordinates. Restored streams need a new live sample.
    """
    from .av_pointer_view import pair
    at = now/1e6
    candidate = None
    boundary = 0.
    if not getattr(eye,"restored",False) and not getattr(eye,"recorded",True):
        last = getattr(eye,"last",None) or {}
        row = getattr(eye,"pointer",None)
        if (row and eye.freshness.summary(at,None)["live"]
                and log.history.available(row["uid"],now)):
            candidate = dict(ref=row["uid"],shape=row["shape"],point=row["point"],
                             sampled=row["sampled"],source=row.get("source","XFixes"))
        else:
            boundary = last.get("acquired",0.)
    if latest and log.history.available(latest,now):
        receipt = log.read(latest)
        result = receipt.get("result") or {}
        if receipt.get("tool") in ("keys","mouse","look"):
            when = result.get("cursor_sampled",result.get("observed"))
            sensed = (result.get("current_at_capture") and receipt.get("picture")
                      or result.get("feedback")=="stream/1" and result.get("cursor_sampled"))
            if (when and sensed and result.get("cursor") is not None and when>=boundary):
                if not candidate or when>candidate["sampled"]:
                    candidate = dict(ref=latest,shape=result["shape"],point=result["cursor"],
                                     sampled=when,source="XQueryPointer")
            elif candidate and (when or receipt.get("arrived",0)/1e6)>candidate["sampled"]:
                candidate = None
    if (candidate and -2.<=at-candidate["sampled"]<=12. and pair(candidate["point"],candidate["shape"])):
        return candidate


def position(log,results,now,name,measurement=None):
    """A cursor is body evidence, not evidence of another person's intent."""
    latest = None
    if (measurement and 0<=now/1e6-measurement["sampled"]<=16.
            and log.history.available(measurement["uid"],now)):
        latest = (measurement["sampled"],measurement["point"],measurement["shape"],
                  measurement["uid"],"桌面指针采样")
    motion = None
    uncertain = None
    for uid in reversed(results[-16:]):
        row = log.read(uid)
        if row.get("tool") in ("mouse","keys") and row.get("status")=="unknown":
            if not motion and 0<=now-row.get("arrived",now)<=600_000_000:
                uncertain = uid
            break
        if not comparable(row) or not log.history.available(uid,now):
            continue
        result = row["result"]
        cursor = result.get("cursor")
        age = now/1e6-result["observed"]
        if not cursor or not -2<=age<=600:
            continue
        if age<=30 and (not latest or result["observed"]>latest[0]):
            source = {"look":"拍照时实测，未操作鼠标","keys":"输入后实测","mouse":"鼠标操作后实测"}[row["tool"]]
            latest = (result["observed"],cursor,result["shape"],uid,source)
        if row["tool"]=="mouse" or row["tool"]=="keys" and result.get("button_cycles"):
            motion = dict(依据=name(uid),操作=result["action"],操作后位置=cursor,
                          操作前位置=result.get("earlier_cursor"),距今秒=round(age,1))
            if motion["操作前位置"] is not None:
                motion["指针净位移像素"] = [b-a for a,b in zip(motion["操作前位置"],cursor)]
            break
    if not latest:
        return None
    at,point,size,ref,source = latest
    reading = dict(最近实测指针=point,当时屏幕宽高=size,距实测秒=round(now/1e6-at,1),
                   依据=name(ref),来源=source)
    if motion:
        reading["我上次操作鼠标的回执"] = motion
        reading["最近实测与那次操作后位置相同"] = motion["操作后位置"]==point
    if uncertain:
        reading["我的一次鼠标操作结果未知"] = name(uncertain)
        report = log.read(uncertain)
        if report.get("arrived") and report.get("order"):
            proposal = log.read(report["order"])
            args = proposal["request"]["args"]
            reading["那次我请求的操作"] = dict(记录=name(report["order"]),
                内容={k:args[k] for k in ("action","x","y","point") if k in args},
                距未知回执秒=round((now-report["arrived"])/1.e6,1),
                实测时间晚于回执=at>report["arrived"]/1.e6)
    return reading


def restrictions(log,results,now,name):
    """Compact feedback about attempted controls in the current scope.

    A past refusal is a measured event at a location, not a permanent
    classification of the visible object or an instruction to try again.
    """
    groups = {}
    for uid in reversed(results[-64:]):
        row = log.read(uid)
        if row["tool"]!="mouse" or row["status"]!="failed" or not log.history.available(uid,now):
            continue
        age = (now-row["arrived"])/1.e6
        if not 0<=age<7200:
            continue
        proposal = log.read(row["order"])
        cmd = proposal["request"]["args"]
        if not all(k in cmd for k in ("x","y","action")):
            continue
        key = (cmd["action"],cmd["x"],cmd["y"],row["result"].get("reason"))
        if key not in groups:
            if len(groups)>=3:
                continue
            groups[key] = dict(操作=key[0],当时位置=list(key[1:3]),未执行原因=key[3],
                               距上次秒=round(age,1),最近回执=name(uid),次数=0)
        groups[key]["次数"] += 1
    return list(groups.values())
