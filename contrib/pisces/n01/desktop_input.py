"""A literal input stream for one physical desktop.

This is a codec, not a macro interpreter. There is no branching, shell,
clipboard, window selection by name or scripted retry. A submitted sequence
owns one effect ID and a private record of the dispatched prefix.
"""
from hashlib import sha256
import json
import re


KEYS = ("Enter","Tab","BackSpace","Escape","Left","Right","Up","Down",
        "Home","End","Page_Up","Page_Down","Shift+Tab","Alt+Tab","Alt+Shift+Tab",
        "Ctrl+f","Ctrl+g","Ctrl+a","Ctrl+z","Ctrl+y","Ctrl+s","Ctrl+n",
        "Ctrl+Home","Ctrl+End","Ctrl+Page_Up","Ctrl+Page_Down","Ctrl+Alt+d",
        "Ctrl+l","Ctrl+t","Ctrl+w","Ctrl+r","Ctrl+p","Ctrl+Tab","Ctrl+Shift+Tab",
        "Alt+Left","Alt+Right","F3","F5","Delete","Shift+Home","Shift+End",
        "Ctrl+Left","Ctrl+Right","Shift+Left","Shift+Right","Shift+Up","Shift+Down",
        "Ctrl+c","Ctrl+d","Ctrl+e","Ctrl+k","Ctrl+u","Ctrl+b","Ctrl+h","Ctrl+j")
# Wire ceilings. Actual dispatch is bounded independently by device grants.
MAX_EVENTS = 96
MAX_TEXT = 1536
WIRE = "input-sequence/2"


def token_of(data):
    raw = json.dumps(data,ensure_ascii=False,separators=(",",":"),sort_keys=True,allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def steps_for(spec):
    args = spec["args"]
    if spec["tool"]=="mouse":
        return [{"mouse":args}]
    # Keep a single measured starting pose in the journal. Expand exactly
    # once per sequence for prediction, on-device validation and recovery.
    if (type(args)!=dict or set(args)-{"events","start","photo"}
            or "photo" in args and args["photo"] is not True):
        raise ValueError("invalid input sequence")
    entries = args.get("events")
    if "start" not in args:
        return entries
    start = args["start"]
    if (type(start)!=dict or set(start)!={"point","shape"} or type(entries)!=list
            or not 1<=len(entries)<=MAX_EVENTS):
        raise ValueError("invalid pointer origin")
    point = start["point"]
    expanded = []
    moved = False
    for item in entries:
        if type(item)!=dict or "mouse" in item:
            raise ValueError("mixed pointer protocols")
        if set(item)=={"step"}:
            actual = relative(item["step"],point,start["shape"])
            point = [actual["x"],actual["y"]]
            expanded.append(dict(mouse=actual))
            moved = True
        else:
            expanded.append(item)
    if not moved:
        raise ValueError("unused pointer origin")
    return expanded


def identifier(spec,i):
    return token_of([WIRE,spec["id"],spec.get("activity"),spec.get("proposal"),
                     spec.get("version"),i,steps_for(spec)[i]])


def permission_limits(permitted):
    g = permitted.get("limits",{})
    return (min(MAX_EVENTS,max(1,int(g.get("events",48)))),
            min(MAX_TEXT,max(1,int(g.get("characters",896)))),
            min(18.,max(.3,float(g.get("seconds",12)))))


def receipt_ok(spec,sequence):
    """Match every actual subevent to the exact transmitted prefix."""
    events = steps_for(spec)
    events_ok(events)
    if (sequence.get("version")!=WIRE or sequence.get("id")!=spec["id"] or
            sequence.get("proposal")!=spec.get("proposal") or
            sequence.get("at_revision")!=spec.get("version") or
            sequence.get("activity")!=spec.get("activity") or
            sequence.get("input")!=token_of(events)):
        raise ValueError("foreign input receipt")
    attempts = sequence["events"]
    count = sequence["confirmed"]
    pending = sequence["unknown"]
    if (type(count)!=int or not 0<=count<=len(events) or
            not isinstance(attempts,list) or len(attempts)>len(events)
            or len(attempts)!=count+int(pending is not None)
            or pending is not None and pending!=count
            or sequence["unsent"]!=list(range(len(attempts),len(events)))):
        raise ValueError("ambiguous prefix")
    for j,item in enumerate(attempts):
        if (item["id"]!=identifier(spec,j) or item["index"]!=j or item["actual"]!=events[j]
                or item["status"]!=("input-confirmed" if j<count else "unknown")
                or item["ended"]<item["began"] or not item.get("basis")):
            raise ValueError("misbound physical event")
        motion = events[j].get("mouse")
        if motion and "step" in motion and (item["basis"].get("origin")!=motion["origin"]
                or j<count and item.get("cursor")!=[motion["x"],motion["y"]]):
            raise ValueError("unverified relative motion")
    if sequence["application"] is not None or sequence["goal"] is not None:
        raise ValueError("physical input cannot certify application success")
    return "unknown" if pending is not None else "ok" if count==len(events) else "partial" if count else "failed"



def events_ok(events):
    if not isinstance(events,list) or not 1<=len(events)<=MAX_EVENTS:
        raise ValueError("one bounded input sequence required")
    total = 0
    relative_mode = endpoint = None
    for entry in events:
        if type(entry)!=dict or len(entry)!=1:
            raise ValueError("one physical input per entry")
        kind,value = next(iter(entry.items()))
        if kind=="mouse":
            validate(value)
            if relative_mode is not None and relative_mode!=("step" in value):
                raise ValueError("mixed pointer protocols")
            relative_mode = "step" in value
            if relative_mode:
                if endpoint and endpoint!=(value["origin"],value["shape"]):
                    raise ValueError("discontinuous pointer trajectory")
                endpoint = ([value["x"],value["y"]],value["shape"])
        elif kind=="text":
            if type(value)!=str or not value or not value.isprintable():
                raise ValueError("expected literal printable text")
            total += len(value)
        elif kind=="key":
            if value not in KEYS:
                raise ValueError("unavailable key")
        else:
            raise ValueError("unknown physical input")
    if total>MAX_TEXT:
        raise ValueError("input exceeds device capacity")


if __package__:
    from .pointer import ACTIONS,validate,STEPS,BUTTONS,MOTOR,relative


# Opt in with --runtime-live --bridge <private-device> --desktop-input.
# The answer decoder uses llguidance==1.9.1. The operator's X11 bridge must
# separately enable desktop_pointer.bundle(keyboard=True) and grant focus
# and save destinations. A keyboard grant cannot be issued by the model.
#
# A final answer may contain {"input":"<右100><下10><click>文字<Enter>"}.
# Ordinary characters type literally (escape '<' as '<<'). New sessions
# bind movement to the measured pointer. Unversioned inputs remain
# readable for older sealed snapshots and their receipts.
# <photo> or <photo x y width height> alone requests a view. The optional
# trailing <photo> explicitly requests a picture after the last event.
# Effects are sequential. A lost receipt may mean partial execution.
def pattern(snap):
    """Same syntax for generation and parsing, with only current point names."""
    key = "|".join(re.escape(x) for x in KEYS)
    if snap.get("motor")==MOTOR:
        button = "|".join([*STEPS,*sorted(BUTTONS)]) if snap.get("pose") else ""
    else:
        targets = [r"[0-9]{1,4} [0-9]{1,4}"]
        for point in (snap.get("aim") or {}).get("points",{}):
            if re.fullmatch("p[0-9]+",point):
                targets.append(point)
        button = "(?:"+"|".join(sorted(ACTIONS))+") (?:"+"|".join(targets)+")"
    options = key+("|"+button if button else "")
    token = "(?:<<|[^<\\x00-\\x1f]|<(?:"+options+")>)"
    photo = r"<photo(?: [0-9]{1,4} [0-9]{1,4} [0-9]{1,4} [0-9]{1,4})?>"
    # Every device already returns its final view. A crop is a single read.
    return "^(?:"+token+"+(?:<photo>)?|"+photo+("|<confirm>" if snap.get("confirmation") else "")+")$"


def instructions(snap):
    if snap.get("motor")==MOTOR:
        mouse = ("指针从实测位置出发，移动单位为原屏幕像素，到边缘停。"
                 +" ".join("<"+s+">" for s in STEPS)
                 +"。在当前位置 <click> 单击、<double_click> 双击、<scroll_up> 上滚、<scroll_down> 下滚。"
                 if snap.get("pose") else "本次没有新的指针实测，可用 <photo> 重新看屏。")
        return ("电脑输入用一个可选的 input 字符串。直接打字，小于号写 <<。动作可连写。"
                +mouse+"<photo> 拍全屏，单独用 <photo 左 上 宽 高> 拍局部。操作效果看持续视野。"
                "键盘 "+" ".join("<"+x+">" for x in KEYS)+"。")
    body = ("对电脑只有一个可选的 input 字符串。普通文字直接打字，字面小于号写 <<。"
        "按键和鼠标放在尖括号内，可连续输入。原屏幕像素左上为 0,0。"
        "鼠标为 <动作 x y>，动作为 "+"、".join(sorted(ACTIONS))+
        "。<photo> 拍全屏，单独用 <photo 左 上 宽 高> 拍局部。操作后自动返回画面。"
        "可用按键 "+" ".join("<"+x+">" for x in KEYS)+"。"
        "切换目标或程序结果不明时，设备会停在已执行前缀。按新画面和回执决定是否继续。")
    if snap.get("aim"):
        body += "本轮显示的点名也可代替 x y。"
    return body


def lower(text,snap):
    """Compile one model-authored string, never an observation or a thought."""
    from . import pointer
    if type(text)!=str or not 0<len(text)<=4096:
        raise ValueError("input 需要一段非空的电脑输入")
    if text=="<confirm>":
        offer = snap.get("confirmation")
        if not offer or offer["intent"]!=snap.get("considers"):
            raise ValueError("当前没有可确认的意向")
        if not can_offer(snap,offer["tool"],offer["args"]):
            raise ValueError("指针起点已改变，不能沿用原输入")
        origins = ((snap["pose"]["ref"],) if snap.get("motor")==MOTOR and
                   targets(offer["tool"],offer["args"]) else ())
        return offer["tool"],offer["args"],origins
    if not re.fullmatch(pattern(snap),text):
        raise ValueError("未知输入标记，按键放在尖括号内，字面小于号写 <<")
    steps,origins = [],[]
    pose = snap.get("pose")
    point = pose["point"] if pose else None
    explicit = False
    for part in re.findall(r"<<|<[^>]+>|[^<]+",text):
        if part=="<<" or not part.startswith("<"):
            value = "<" if part=="<<" else part
            if steps and "text" in steps[-1]:
                steps[-1]["text"] += value
            else:
                steps.append(dict(text=value))
            continue
        name,*args = part[1:-1].split()
        if name=="photo":
            if not steps:
                return "look",dict(box=list(map(int,args))) if args else {},()
            explicit = snap.get("motor")==MOTOR
            continue
        if snap.get("motor")==MOTOR and (name in STEPS or name in BUTTONS):
            arg = pointer.relative(name,point,pose["shape"])
            point = [arg["x"],arg["y"]]
            steps.append(dict(mouse=arg))
            if not origins:
                origins.append(pose["ref"])
        elif name in ACTIONS:
            if len(args)==1:
                arg,source = pointer.resolve_site(snap,dict(action=name,point=args[0]))
                origins.append(source)
            else:
                arg = dict(action=name,x=int(args[0]),y=int(args[1]))
            steps.append(dict(mouse=arg))
        else:
            steps.append(dict(key=name))
    events_ok(steps)
    if len(steps)==1 and "mouse" in steps[0] and not explicit:
        return "mouse",steps[0]["mouse"],tuple(origins)
    args = dict(events=steps)
    if snap.get("motor")==MOTOR and origins:
        args["start"] = dict(point=pose["point"],shape=pose["shape"])
        args["events"] = [dict(step=e["mouse"]["step"]) if "mouse" in e else e for e in steps]
    if explicit:
        args["photo"] = True
    return "keys",args,tuple(origins)


def render(tool,args):
    """An intention is displayed in resolved coordinates, never recycled sites."""
    if tool=="look":
        return "<photo"+"".join(" "+str(x) for x in args.get("box",[]))+">"
    if tool!="mouse" and tool!="keys":
        raise ValueError("no keyboard encoding")
    steps = steps_for(dict(tool=tool,args=args))
    events_ok(steps)
    parts = []
    for step in steps:
        if "text" in step:
            parts.append(step["text"].replace("<","<<"))
        elif "key" in step:
            parts.append("<"+step["key"]+">")
        else:
            arg = step["mouse"]
            parts.append("<"+arg["step"]+">" if "step" in arg else "<{action} {x} {y}>".format(**arg))
    return "".join(parts)+("<photo>" if args.get("photo") else "")


def can_offer(snap,tool,args):
    moves = targets(tool,args)
    if snap.get("motor")!=MOTOR or not moves:
        return True
    pose = snap.get("pose")
    return bool(pose and all("step" in move for move in moves) and
                moves[0]["origin"]==pose["point"] and moves[0]["shape"]==pose["shape"])


def check_anchors(previous,current):
    """A shorthand must not silently refer to changed pixels or a new site."""
    def key(item):
        return item["method"],item["shape"],item.get("seal")
    if [key(x) for x in previous]!=[key(x) for x in current]:
        raise ValueError("原目标的可见内容已经改变，请用当前画面决定新输入")


def targets(tool,args):
    if tool=="mouse":
        return [args]
    return [e["mouse"] for e in steps_for(dict(tool=tool,args=args)) if "mouse" in e] if tool=="keys" else []


def path(sequence):
    """The actual pointer trace can survive private compaction of device details."""
    if "events" not in sequence:
        return sequence.get("path",[])
    return [[e["actual"]["mouse"]["step"],*e["cursor"]]
            for e in sequence["events"] if e.get("status")=="input-confirmed"
            and e.get("cursor") and "step" in e["actual"].get("mouse",{})]


def compact_result(raw):
    from .conjecture import digest
    seq = raw["sequence"]
    progress = {k:v for k,v in seq.items() if k!="events"}
    progress["event_digest"] = digest(seq["events"])
    motion = path(seq)
    if motion:
        progress["path"] = motion
    return dict(raw,sequence=progress)
