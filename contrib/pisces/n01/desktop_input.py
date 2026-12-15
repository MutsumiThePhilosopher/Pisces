"""A literal input stream for one physical desktop.

This is a codec, not a macro interpreter. There is no branching, shell,
clipboard, window selection by name or scripted retry. A submitted sequence
owns one effect ID, one receipt, and one final picture.
"""
import re


KEYS = ("Enter","Tab","BackSpace","Escape","Left","Right","Up","Down",
        "Home","End","Page_Up","Page_Down","Shift+Tab","Alt+Tab","Alt+Shift+Tab",
        "Ctrl+f","Ctrl+g","Ctrl+a","Ctrl+z","Ctrl+y","Ctrl+s","Ctrl+n",
        "Ctrl+Home","Ctrl+End","Ctrl+Page_Up","Ctrl+Page_Down","Ctrl+Alt+d")
MAX_EVENTS = 20
MAX_TEXT = 384


def events_ok(events):
    if not isinstance(events,list) or not 1<=len(events)<=MAX_EVENTS:
        raise ValueError("one bounded input sequence required")
    total = 0
    for entry in events:
        if type(entry)!=dict or len(entry)!=1:
            raise ValueError("one physical input per entry")
        kind,value = next(iter(entry.items()))
        if kind=="mouse":
            validate(value)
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
    from .pointer import ACTIONS,validate


# Opt in with --runtime-live --bridge <private-device> --desktop-input.
# The answer decoder uses llguidance==1.9.1. The operator's X11 bridge must
# separately enable desktop_pointer.bundle(keyboard=True) and grant focus
# and save destinations. A keyboard grant cannot be issued by the model.
#
# A final answer may contain {"input":"<click 380 235>文字<Enter><Ctrl+s>"}.
# Ordinary characters type literally (escape '<' as '<<'). Named screen
# points last one observation. A pending prediction may offer <confirm>
# for the previous resolved input. It cannot retarget an old name.
# <photo> or <photo x y width height> alone requests a view. The optional
# trailing <photo> uses the receipt already captured after the last event.
# Effects are sequential. A lost receipt may mean partial execution.
def pattern(snap):
    """Same syntax for generation and parsing, with only current point names."""
    key = "|".join(re.escape(x) for x in KEYS)
    targets = [r"[0-9]{1,4} [0-9]{1,4}"]
    for point in (snap.get("aim") or {}).get("points",{}):
        if re.fullmatch("p[0-9]+",point):
            targets.append(point)
    button = "(?:"+"|".join(sorted(ACTIONS))+") (?:"+"|".join(targets)+")"
    token = "(?:<<|[^<\\x00-\\x1f]|<(?:"+key+"|"+button+")>)"
    photo = r"<photo(?: [0-9]{1,4} [0-9]{1,4} [0-9]{1,4} [0-9]{1,4})?>"
    # Every device already returns its final view. A crop is a single read.
    return "^(?:"+token+"+(?:<photo>)?|"+photo+("|<confirm>" if snap.get("confirmation") else "")+")$"


def instructions(snap):
    body = ("对电脑只有一个可选的 input 字符串。普通文字直接打字，字面小于号写 <<。"
        "按键和鼠标放在尖括号内，可连续输入。原屏幕像素左上为 0,0。"
        "鼠标为 <动作 x y>，动作为 "+"、".join(sorted(ACTIONS))+
        "。<photo> 拍全屏，单独用 <photo 左 上 宽 高> 拍局部。操作后自动返回画面。"
        "可用按键 "+" ".join("<"+x+">" for x in KEYS)+"。")
    if snap.get("aim"):
        body += "本轮显示的点名也可代替 x y。"
    return body


def lower(text,snap):
    """Compile one model-authored string, never an observation or a thought."""
    from . import pointer
    if type(text)!=str or not 0<len(text)<=1200:
        raise ValueError("input 需要一段非空的电脑输入")
    if text=="<confirm>":
        offer = snap.get("confirmation")
        if not offer or offer["intent"]!=snap.get("considers"):
            raise ValueError("当前没有可确认的意向")
        return offer["tool"],offer["args"],()
    if not re.fullmatch(pattern(snap),text):
        raise ValueError("未知输入标记，按键放在尖括号内，字面小于号写 <<")
    steps,origins = [],[]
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
            continue
        if name in ACTIONS:
            if len(args)==1:
                arg,source = pointer.resolve_site(snap,dict(action=name,point=args[0]))
                origins.append(source)
            else:
                arg = dict(action=name,x=int(args[0]),y=int(args[1]))
            steps.append(dict(mouse=arg))
        else:
            steps.append(dict(key=name))
    events_ok(steps)
    if len(steps)==1 and "mouse" in steps[0]:
        return "mouse",steps[0]["mouse"],tuple(origins)
    return "keys",dict(events=steps),tuple(origins)


def render(tool,args):
    """An intention is displayed in resolved coordinates, never recycled sites."""
    if tool=="look":
        return "<photo"+"".join(" "+str(x) for x in args.get("box",[]))+">"
    if tool!="mouse" and tool!="keys":
        raise ValueError("no keyboard encoding")
    steps = [{"mouse":args}] if tool=="mouse" else args["events"]
    events_ok(steps)
    parts = []
    for step in steps:
        if "text" in step:
            parts.append(step["text"].replace("<","<<"))
        elif "key" in step:
            parts.append("<"+step["key"]+">")
        else:
            parts.append("<{action} {x} {y}>".format(**step["mouse"]))
    return "".join(parts)


def check_anchors(previous,current):
    """A shorthand must not silently refer to changed pixels or a new site."""
    def key(item):
        return item["method"],item["shape"],item.get("seal")
    if [key(x) for x in previous]!=[key(x) for x in current]:
        raise ValueError("原目标的可见内容已经改变，请用当前画面决定新输入")


def targets(tool,args):
    if tool=="mouse":
        return [args]
    return [e["mouse"] for e in args.get("events",()) if "mouse" in e] if tool=="keys" else []
