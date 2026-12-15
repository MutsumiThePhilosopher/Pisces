"""Tie a physical pointing action to the pixels that informed it.

Only a small target region is compared. Independent changes elsewhere must
not cause endless re-planning. This file has no device or controller access.
"""
from hashlib import sha256

ACTIONS = {"move","click","double_click","scroll_up","scroll_down"}
MOTOR = "relative/1"
STEPS = {name+str(n):(dx*n,dy*n)
         for name,dx,dy in (("上",0,-1),("下",0,1),("左",-1,0),("右",1,0))
         for n in (1,10,100)}
BUTTONS = ACTIONS-{"move"}


def relative(token,point,shape):
    """Model the actual device clamp after each step, including at the edges."""
    if (type(token)!=str or token not in STEPS and token not in BUTTONS or
            type(shape)!=list or len(shape)!=2 or type(point)!=list or len(point)!=2 or
            any(type(n)!=int or not 1<=n<=4096 for n in shape) or
            any(type(p)!=int or not 0<=p<n for p,n in zip(point,shape))):
        raise ValueError("invalid pointer step or origin")
    dx,dy = STEPS.get(token,(0,0))
    x,y = point
    return dict(action="move" if token in STEPS else token,
                x=min(shape[0]-1,max(0,x+dx)),y=min(shape[1]-1,max(0,y+dy)),
                step=token,origin=list(point),shape=list(shape))


def register(snap,frames):
    """Shared visual and motor coordinates. No semantic targets or actions."""
    if snap.get("motor")==MOTOR or "mouse" not in snap.get("tools",()):
        return
    thread = snap.get("investigating") or {}
    for i,frame in enumerate(frames,1):
        area = frame.get("area") or {}
        if frame.get("matched") and thread.get("早先位置"):
            area = dict(sites=thread["早先位置"],rect=frame["context"]["rect"])
        if not area.get("sites"):
            continue
        x,y,w,h = area["rect"]
        spots = {}
        for u,v in sorted(area["sites"],key=lambda pair:(pair[1],pair[0])):
            if not (x<=u<x+w and y<=v<y+h):
                continue
            spots["p"+str(len(spots)+1)] = dict(屏幕坐标=[u,v],
                    图内横纵百分比=[round(100*(u-x)/w),round(100*(v-y)/h)])
        if spots:
            snap["aim"] = dict(source=frame["source"],image=i,points=spots)
            return


def resolve_site(snap,args):
    """Resolve only a model-specified point shown for this exact view."""
    view = snap.get("aim") or {}
    point = args.get("point")
    if (set(args)!={"action","point"} or type(point)!=str
            or point not in view.get("points",{})):
        raise ValueError("point 只接受本轮局部的点名，与 x、y 二选一")
    x,y = view["points"][point]["屏幕坐标"]
    bound = dict(action=args["action"],x=x,y=y)
    validate(bound)
    return bound,view["source"]


def validate(args):
    if type(args)!=dict:
        raise ValueError("invalid pointer record")
    if "step" in args:
        if (type(args.get("x"))!=int or type(args.get("y"))!=int or
                args!=relative(args["step"],args.get("origin"),args.get("shape"))):
            raise ValueError("the pointer trajectory has changed")
        return
    if (set(args)!={"action","x","y"} or type(args.get("action"))!=str
            or args["action"] not in ACTIONS):
        raise ValueError("mouse 需要 action、x、y，动作应为 move、click、double_click、scroll_up 或 scroll_down")
    if any(type(args[k])!=int or not 0<=args[k]<4096 for k in ("x","y")):
        raise ValueError("x、y 需要屏幕上的整数像素坐标")


def cells(x,y,w,h):
    """Correspondence with the integer cell boundaries in reduce_display."""
    if not (160<=w<=4096 and 100<=h<=2400 and 0<=x<w and 0<=y<h):
        raise ValueError("out_of_range")
    i,j = ((x+1)*160-1)//w,((y+1)*100-1)//h
    return max(0,i-2),max(0,j-2),min(160,i+3),min(100,j+3)


def neighborhood(raw,shape,args):
    """Hash a region of the area-averaged screen the model was shown."""
    if len(raw)!=48000:
        raise ValueError("no_screen")
    a,b,c,d = cells(args["x"],args["y"],*shape)
    row = b"".join(raw[(160*j+a)*3:(160*j+c)*3] for j in range(b,d))
    return sha256(row).hexdigest()


def check_pixels(field,shape,args,anchor):
    """Recompute exactly the same small neighborhood on the device."""
    w,h = shape
    if shape!=anchor["shape"] or len(field)!=w*h*3:
        return False
    x,y = args["x"],args["y"]
    if anchor["method"]=="native":
        left,top,right,bottom = native_box(x,y,w,h)
        part = b"".join(field[(w*j+left)*3:(w*j+right)*3] for j in range(top,bottom))
    elif anchor["method"]=="overview":
        a,b,c,d = cells(x,y,w,h)
        part = bytearray()
        for j in range(b,d):
            top,bottom = j*h//100,(j+1)*h//100
            for i in range(a,c):
                left,right = i*w//160,(i+1)*w//160
                n = (right-left)*(bottom-top)
                for k in range(3):
                    total = sum(sum(field[(w*t+left)*3+k:(w*t+right)*3:3]) for t in range(top,bottom))
                    part.append((total+n//2)//n)
    else:
        return False
    return sha256(part).hexdigest()==anchor["seal"]


def native_box(x,y,w,h):
    return max(0,x-18),max(0,y-18),min(w,x+19),min(h,y+19)


def anchor(log,snap,args):
    """Only the current overview or a real, current capture can authorize a click."""
    from . import visual_memory as v
    validate(args)
    x,y = args["x"],args["y"]
    if "step" in args and args["action"]=="move":
        pose = snap.get("pose") or {}
        if pose.get("shape")!=args["shape"] or not pose.get("ref"):
            raise ValueError("需先实测指针和屏幕大小")
        return dict(ref=pose["ref"],shape=pose["shape"],method="motion")
    if snap["images"]:
        key = snap["images"][0]
        data = log.read(key)
        detail = data["result"]
        if data["tool"] in ("look","mouse","keys") and detail.get("current_at_capture"):
            w,h = detail["shape"]
            a,b,c,d = native_box(x,y,w,h)
            i,j,s,t = detail["box"]
            if i<=a<=x<c<=i+s and j<=b<=y<d<=j+t:
                im = v.retrieve(log.db,data["picture"])
                crop = im.crop((a-i,b-j,c-i,d-j))
                return dict(ref=key,shape=[w,h],method="native",seal=sha256(crop.tobytes()).hexdigest())
    for detail in (snap.get("detail"),snap.get("panorama")):
        if not detail:
            continue
        w,h = detail["shape"]
        i,j,s,t = detail["rect"]
        if i<=x<i+s and j<=y<j+t:
            from . import sensory
            packet = sensory.locate(log,detail["ref"])
            pixels = sensory.native_field(packet)
            a,b,c,d = native_box(x,y,w,h)
            patch = b"".join(pixels[(w*n+a)*3:(w*n+c)*3] for n in range(b,d))
            return dict(ref=detail["ref"],shape=[w,h],method="native",seal=sha256(patch).hexdigest())
    context = snap.get("pointing")
    if not context:
        raise ValueError("需先观察当前屏幕，历史图像不能用作当前点击依据")
    ref = context["ref"]
    w,h = context["shape"]
    if not 0<=x<w or not 0<=y<h:
        raise ValueError("坐标在当前屏幕之外")
    if args["action"]=="move":
        return dict(ref=ref,shape=[w,h],method="motion")
    if not context["visible"]:
        raise ValueError("点击位置超出本次实时视野，可先用 look 查看")
    raw = v.overview(log,ref).tobytes()
    if sha256(raw).hexdigest()!=log.read(ref)["screen"]:
        raise ValueError("当前图像依据丢失")
    return dict(ref=ref,shape=[w,h],method="overview",seal=neighborhood(raw,[w,h],args))
