"""Synthetic schedule images. Only the renderer and the independent scorer see facts."""
from dataclasses import dataclass
import hashlib

import numpy as np

from glyph_raster import ffi, lib, ALPHA8, CLEAR, OVER


GROUPS = (("读书小组", "羽球活动", "合唱排练", "绘画交流", "项目周会", "志愿服务", "英语角", "园艺课程"),
          ("天文观测", "晨跑小队", "咖啡分享", "社团例会", "乐队排练", "摄影出行", "围棋社", "手工教室"))
TIMES = ("周五　14:00 开始", "周五　16:00 开始")
H,W = 80,256


@dataclass(frozen=True)
class Plan:
    stream: np.ndarray
    before: np.ndarray
    after: np.ndarray
    index: np.ndarray


def timeline(seed, n, *, interruption=0):
    """Each independent background contains a full factorial of old and new facts.

    Earlier and later values are independent. All other events including the
    final cue are fixed in the four alternatives. Only raw images reach a reader.
    """
    rng = np.random.default_rng(seed)
    count = len(GROUPS[0])
    examples, first, last, index = [], [], [], []
    for _ in range(n):
        active = rng.choice(count, 4, replace=False)
        target = active[0]
        topics = np.r_[rng.permutation(active),rng.permutation(active)]
        others = [t for t in range(count) if t!=target]
        filler = rng.choice(others,size=interruption)
        topics = np.r_[topics,filler]
        values = rng.integers(2,size=len(topics))
        i,j = np.flatnonzero(topics==target)
        for old in (0,1):
            for new in (0,1):
                values[i],values[j] = old,new
                examples.append(np.r_[topics*3+values,target*3+2])
                first.append(old)
                last.append(new)
                index.append(j)
    return Plan(np.asarray(examples),np.asarray(first),np.asarray(last),np.asarray(index))


def interrupt(plan, seed, length):
    """Add unrelated traffic to identical existing backgrounds in all four cases."""
    rng = np.random.default_rng(seed)
    noise = []
    for row in plan.stream[::4]:
        others = [j for j in range(len(GROUPS[0])) if j!=row[-1]//3]
        noise.append(3*rng.choice(others,length)+rng.integers(2,size=length))
    return Plan(np.column_stack([plan.stream[:,:-1],np.repeat(noise,4,axis=0),plan.stream[:,-1]]),
                plan.before,plan.after,plan.index)


def render(pool, style):
    """Render whole card luminance with Pango on an off-screen surface."""
    if style not in ("base","moved","font"):
        raise ValueError(style)
    surface = lib.cairo_image_surface_create(ALPHA8,W,H)
    ctx = lib.cairo_create(surface)
    layout = lib.pango_cairo_create_layout(ctx)
    images = []
    try:
        values = ffi.buffer(lib.cairo_image_surface_get_data(surface),H*W)
        for name in GROUPS[pool]:
            for when in (*TIMES,""):
                lib.cairo_set_operator(ctx,CLEAR)
                lib.cairo_paint(ctx)
                lib.cairo_set_operator(ctx,OVER)
                lib.cairo_set_source_rgba(ctx,1,1,1,1)
                items = ((name,"Bold",18,12,8),(when,"",17,12 if style!="moved" else 88,42))
                for words,weight,size,x,y in items:
                    family = "Serif" if style=="font" else "Sans"
                    font = lib.pango_font_description_from_string((family+" "+weight).encode())
                    lib.pango_font_description_set_absolute_size(font,round(size*1024))
                    lib.pango_layout_set_font_description(layout,font)
                    lib.pango_font_description_free(font)
                    lib.cairo_move_to(ctx,x,y)
                    lib.pango_layout_set_text(layout,words.encode(),-1)
                    lib.pango_cairo_show_layout(ctx,layout)
                lib.cairo_surface_flush(surface)
                images.append(np.frombuffer(values,dtype=np.uint8).reshape(H,W).copy())
        result = np.asarray(images)
        if len(np.unique(result.reshape(len(images),-1),axis=0))!=len(images):
            raise RuntimeError("renderer did not distinguish every visible card")
        return result
    finally:
        lib.g_object_unref(layout)
        lib.cairo_destroy(ctx)
        lib.cairo_surface_destroy(surface)


def fingerprint(images):
    return hashlib.sha256(np.ascontiguousarray(images).tobytes()).hexdigest()


def project(images, seed, width=128):
    """Same linear map for every image, with no crops or text-specific features."""
    n,h,w = images.shape
    pooled = images.reshape(n,h//2,2,w//2,2).mean((2,4)).astype(np.float32)/255.
    matrix = np.random.default_rng(seed).standard_normal((h*w//4,width),dtype=np.float32)
    return pooled.reshape(n,-1) @ matrix / np.float32(24)
