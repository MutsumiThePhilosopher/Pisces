"""Register the actual hardware pointer overlay separately from the root.

X11 captures generally lack this layer. No arrow is invented if the layer
is missing. Click validation, native scene change and historical comparison
remain based on the unoccluded root. All rectangle units are root pixels.
"""
import base64
from hashlib import sha256
import json
import math
import re

import numpy as np
from PIL import Image

from .conjecture import canonical
from .trajectory import attachment,materialize,unpack


def pair(point,shape):
    return (type(point)==list and len(point)==2 and all(
        type(n)==int and 0<=n<s for n,s in zip(point,shape,strict=True)))


def check_point(item,shape,at):
    if (not isinstance(item,dict) or not pair(item.get("point"),shape)
            or type(item.get("sampled")) not in (float,int)
            or not math.isfinite(item["sampled"]) or not abs(item["sampled"]-at)<=.25
            or not re.fullmatch("[a-f0-9]{64}",item.get("sha256",""))):
        raise ValueError("unregistered pointer layer")


def decode(layer,shape,at):
    check_point(layer,shape,at)
    if (set(layer)!={"format","shape","point","hot","pixels","sha256","sampled"}
            or layer["format"]!="xfixes-argb/1" or not pair(layer["shape"],[129,129])
            or not pair(layer["hot"],layer["shape"]) or not isinstance(layer["pixels"],str)
            or len(layer["pixels"])>16384):
        raise ValueError("unsupported pointer image")
    w,h = layer["shape"]
    raw = unpack(base64.b64decode(layer["pixels"],validate=True),4*w*h)
    if len(raw)!=4*w*h or sha256(raw).hexdigest()!=layer["sha256"]:
        raise ValueError("corrupt pointer image")
    pixels = np.frombuffer(raw,np.uint8).reshape(h,w,4)
    if (pixels[:,:,1:]>pixels[:,:,:1]).any():
        raise ValueError("expected premultiplied colors")
    return pixels


def validate_camera(row):
    camera = row.get("camera") or {}
    pos = camera.get("cursor")
    if pos is not None:
        check_point(pos,row["shape"],row["acquired"])
    fallback = camera.get("position")
    if fallback is not None and (not isinstance(fallback,dict) or pos is not None
            or set(fallback)!={"point","sampled","source"} or fallback["source"]!="XQueryPointer"
            or not pair(fallback["point"],row["shape"]) or type(fallback["sampled"]) not in (int,float)
            or not abs(fallback["sampled"]-row["acquired"])<=.25):
        raise ValueError("unbound cursor position")
    layer = camera.get("layer")
    if layer is not None:
        decode(layer,row["shape"],row["acquired"])
        if not pos or any(pos[k]!=layer[k] for k in ("sha256","sampled","point")):
            raise ValueError("pointer position contradicts its layer")


def store(db,block,observed):
    layer = dict(block["layer"])
    decode(layer,observed["shape"],observed["observed"])
    if layer["point"]!=observed["cursor"]:
        raise ValueError("unmatched pointing receipt")
    # The sample time belongs to the encounter, not to the image identity.
    observed["cursor_sampled"] = layer.pop("sampled")
    return attachment(db,canonical(layer).encode())


def compose(image,layer,shape,at,box):
    """Clip the premultiplied XFixes sprite to an exact unscaled crop."""
    pixels = decode(layer,shape,at)
    x,y,w,h = box
    if (image.size!=(w,h) or image.mode!="RGB" or x<0 or y<0 or
            x+w>shape[0] or y+h>shape[1]):
        raise ValueError("pointer requires native aligned pixels")
    u,v = layer["point"]
    a,b = layer["hot"]
    left,top = u-a-x,v-b-y
    start,up = max(left,0),max(top,0)
    end,down = min(left+pixels.shape[1],w),min(top+pixels.shape[0],h)
    if end<=start or down<=up:
        return image,None
    patch = (start,up,end,down)
    fg = pixels[up-top:down-top,start-left:end-left].astype(np.uint16)
    if not fg[:,:,0].any():
        return image,None
    bg = np.asarray(image.crop(patch),np.uint16)
    mixed = fg[:,:,1:]+(bg*(255-fg[:,:,:1])+127)//255
    result = image.copy()
    result.paste(Image.fromarray(mixed.astype(np.uint8)),patch)
    return result,dict(point=[u,v],sampled=layer["sampled"],sha256=layer["sha256"])


def receipt(db,row,image):
    layer = row["picture"].get("layer")
    info = row["result"]
    if not layer or not info.get("current_at_capture"):
        return image,None
    sprite = json.loads(materialize(db,layer))
    sprite["sampled"] = info["cursor_sampled"]
    if sprite["point"]!=info["cursor"]:
        raise ValueError("different cursor receipt")
    return compose(image,sprite,info["shape"],info["observed"],info["box"])


def vicinity(image,info,point):
    """A native view around the measured hot spot, even on a screen edge."""
    x,y,w,h = info["box"]
    u,v = point
    if not (x<=u<x+w and y<=v<y+h):
        return None
    a,b = min(256,w),min(168,h)
    if a==w and b==h:
        return None
    left = min(max(0,u-x-a//2),w-a)
    top = min(max(0,v-y-b//2),h-b)
    return image.crop((left,top,left+a,top+b)),[x+left,y+top,a,b]


def picture_key(pic):
    return (pic["seal"],pic.get("layer"))


def mark(image,point,shape,*,locator=False):
    """High-contrast hollow ring on the final model-size RGB copy only.

    The center is the measured hot spot, not the top left of the cursor
    bitmap. Keep it open even against a tiny glyph or a text caret.
    """
    from PIL import ImageDraw
    if not pair(point,shape) or min(image.size)<32:
        raise ValueError("unusable pointing plane")
    x,y = [min(n-1,int((p+.5)*n/d)) for p,d,n in zip(point,shape,image.size,strict=True)]
    copy = image.copy()
    draw = ImageDraw.Draw(copy)
    radius = min(13,max(6,min(copy.size)//15))
    for r,ink,width in ((radius+2,"black",2),(radius,"#ffdf00",3),(radius-3,"black",1)):
        draw.ellipse((x-r,y-r,x+r,y+r),outline=ink,width=width)
    if locator:
        draw.ellipse((x-2,y-2,x+2,y+2),fill="white")
    return copy,[x,y]


def visible(frames,snap):
    """Expose the current pose in every desktop turn that has a measurement.

    Never superimpose a new position on a different observation. If only
    a crop, old pair, or differently timed image is present, accompany
    it with an explicitly labeled coordinate diagram. No invented pixels
    participate in scene-change detection or input validation.
    """
    from . import neural_worker as worker
    pose = snap.get("pose")
    if not pose:
        return frames
    shape,point,ref = pose["shape"],pose["point"],pose["ref"]
    result = list(frames)
    projected = next((i for i,f in enumerate(result) if f["source"]==ref and (
        f["key"] in ("overview","panorama") or f["key"]=="requested-view"
        and f.get("box")==[0,0,*shape])),None)
    locator = projected is None
    if locator:
        # Keep both observations of a temporal comparison exactly as seen.
        w,h = shape
        size = (max(36,round(272*w/max(shape))),max(36,round(272*h/max(shape))))
        image = Image.new("RGB",size,"#24313e")
        entry = dict(key="pointer-locator",source=ref,shape=list(size))
        projected = min(len(result),2)
        result = result[:projected]+[entry]
    else:
        original = result[projected]
        entry = result[projected] = dict(original)
        pixels = worker.un64(entry["rgb"])
        if sha256(pixels).hexdigest()!=entry["view"]:
            raise ValueError("different pointer backdrop")
        image = Image.frombytes("RGB",tuple(entry["shape"]),pixels)
    marked,center = mark(image,point,shape,locator=locator)
    rgb = marked.tobytes()
    entry.update(rgb=worker.b64(rgb),view=sha256(rgb).hexdigest(),
                 cursor_mark=dict(center=center,point=point,when=pose["sampled"],map=locator))
    snap["locator"] = dict(figure=projected+1,map=locator,source=ref,center=center)
    snap["data"]["指针定位"] = dict(图号=projected+1,黄圈中心原屏像素=point,
          范围="全屏位置示意图，不是桌面内容" if locator else "黄圈是实测指针标记，不属于桌面内容")
    return result
